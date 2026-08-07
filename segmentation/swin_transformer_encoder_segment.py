import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange
from timm.models.layers import DropPath, to_2tuple, trunc_normal_


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))

        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        relative_position_bias = relative_position_bias.view(self.window_size[0] * self.window_size[1],
                                                             self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must be in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        if self.shift_size > 0:
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))

            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            mask_windows = window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None
        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        attn_windows = self.attn(x_windows, mask=self.attn_mask)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class BasicLayer(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias, qk_scale=qk_scale,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer)
            for i in range(depth)])

        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)

        if self.downsample is not None:
            x = self.downsample(x)
        return x


class PatchMerging(nn.Module):
    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        B, L, C = x.shape
        H, W = self.input_resolution

        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, C)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.view(B, -1, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x


class PatchEmbed(nn.Module):
    def __init__(self, img_size=128, patch_size=4, in_chans=1, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.num_patches = self.patches_resolution[0] * self.patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x


class ChannelAttention(nn.Module):

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return x * self.sigmoid(out)


class SpatialAttention(nn.Module):

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(x_cat))
        return x * attention


class CBAM(nn.Module):

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention()

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class ASPPModule(nn.Module):

    def __init__(self, in_channels, out_channels, atrous_rates=[6, 12, 18]):
        super().__init__()
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.atrous_convs = nn.ModuleList()
        for rate in atrous_rates:
            self.atrous_convs.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=rate, dilation=rate, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ))

        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.project = nn.Sequential(
            nn.Conv2d(out_channels * (2 + len(atrous_rates)), out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        features = []
        features.append(self.conv1x1(x))

        for atrous_conv in self.atrous_convs:
            features.append(atrous_conv(x))

        global_feat = self.global_pool(x)
        global_feat = F.interpolate(global_feat, size=x.shape[2:], mode='bilinear', align_corners=False)
        features.append(global_feat)

        concat_feat = torch.cat(features, dim=1)
        return self.project(concat_feat)


class MultiScaleFusion(nn.Module):

    def __init__(self, channels_list, out_channels):
        super().__init__()
        self.laterals = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ) for ch in channels_list
        ])

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(out_channels * len(channels_list), out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, features, target_size):
        outputs = []
        for feat, lateral in zip(features, self.laterals):
            feat = lateral(feat)
            feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            outputs.append(feat)

        fused = torch.cat(outputs, dim=1)
        return self.fusion_conv(fused)


class DecoderBlock(nn.Module):

    def __init__(self, in_channels, skip_channels, out_channels,
                 use_attention=True, use_aspp=False, upsample_mode='transpose'):
        super().__init__()
        self.use_attention = use_attention
        self.use_aspp = use_aspp
        self.upsample_mode = upsample_mode

        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        )

        self.upsample_norm = nn.BatchNorm2d(out_channels)
        self.upsample_act = nn.ReLU(inplace=True)

        if skip_channels > 0:
            self.skip_conv = nn.Sequential(
                nn.Conv2d(skip_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
            fusion_channels = out_channels * 2
        else:
            self.skip_conv = None
            fusion_channels = out_channels

        if use_aspp:
            self.aspp = ASPPModule(fusion_channels, out_channels)
            conv_in_channels = out_channels
        else:
            self.aspp = None
            conv_in_channels = fusion_channels

        self.conv_block = nn.Sequential(
            nn.Conv2d(conv_in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # 注意力机制
        if use_attention:
            self.attention = CBAM(out_channels)

        self.dropout = nn.Dropout2d(0.1)

    def forward(self, x, skip=None):
        x = self.upsample(x)

        if skip is not None and self.skip_conv is not None:
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)

            skip = self.skip_conv(skip)
            x = torch.cat([x, skip], dim=1)

        if self.aspp is not None:
            x = self.aspp(x)

        x = self.conv_block(x)

        if self.use_attention:
            x = self.attention(x)

        # Dropout
        x = self.dropout(x)

        return x


class SwinSegNet(nn.Module):
    def __init__(self,
                 img_size=128,
                 patch_size=4,
                 in_chans=1,
                 num_classes=4,
                 embed_dim=96,
                 depths=[2, 2, 6, 2],
                 num_heads=[3, 6, 12, 24],
                 window_size=4,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.1,
                 attn_drop_rate=0.1,
                 drop_path_rate=0.2,
                 norm_layer=nn.LayerNorm,
                 ape=False,
                 patch_norm=True,
                 use_checkpoint=False,
                 deep_supervision=True,
                 use_attention=True,
                 use_aspp=True,
                 use_multiscale_fusion=False):

        super().__init__()

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.deep_supervision = deep_supervision
        self.use_attention = use_attention
        self.use_aspp = use_aspp
        self.use_multiscale_fusion = use_multiscale_fusion

        self.encoder_final_dim = int(embed_dim * 2 ** (self.num_layers - 1))

        # Patch embedding
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans,
            embed_dim=embed_dim, norm_layer=norm_layer if patch_norm else None)
        num_patches = self.patch_embed.num_patches
        self.patches_resolution = self.patch_embed.patches_resolution

        if ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                dim=int(embed_dim * 2 ** i_layer),
                input_resolution=(
                    self.patches_resolution[0] // (2 ** i_layer),
                    self.patches_resolution[1] // (2 ** i_layer)
                ),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint
            )
            self.layers.append(layer)

        final_dim = int(embed_dim * 2 ** (self.num_layers - 1))
        self.norm = norm_layer(final_dim)

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.feature_dims = [int(embed_dim * 2 ** i) for i in range(self.num_layers)]

        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(
                final_dim, self.feature_dims[-2], self.feature_dims[-2],
                use_attention=use_attention, use_aspp=use_aspp
            ),

            DecoderBlock(
                self.feature_dims[-2], self.feature_dims[-3], self.feature_dims[-3],
                use_attention=use_attention, use_aspp=False
            ),

            DecoderBlock(
                self.feature_dims[-3], self.feature_dims[0], self.feature_dims[0],
                use_attention=use_attention, use_aspp=False
            ),

            DecoderBlock(
                self.feature_dims[0], 0, 48,
                use_attention=False, use_aspp=False
            )
        ])

        if use_multiscale_fusion:
            self.multiscale_fusion = MultiScaleFusion(
                channels_list=[48, self.feature_dims[0], self.feature_dims[1], self.feature_dims[2]],
                out_channels=32
            )
            final_in_channels = 32
        else:
            self.multiscale_fusion = None
            final_in_channels = 48

        self.final_conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 64x64 → 128x128
            nn.Conv2d(final_in_channels, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            nn.Dropout2d(0.1),
            nn.Conv2d(16, num_classes, 1)
        )

        if deep_supervision:
            self.aux_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(self.feature_dims[-2], 32, 3, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                    nn.Dropout2d(0.1),
                    nn.Conv2d(32, num_classes, 1)
                ),
                nn.Sequential(
                    nn.Conv2d(self.feature_dims[-3], 32, 3, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                    nn.Dropout2d(0.1),
                    nn.Conv2d(32, num_classes, 1)
                ),
                nn.Sequential(
                    nn.Conv2d(self.feature_dims[0], 32, 3, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                    nn.Dropout2d(0.1),
                    nn.Conv2d(32, num_classes, 1)
                )
            ])

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    def forward_encoder(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        features = []

        H, W = self.patches_resolution[0], self.patches_resolution[1]
        patch_feat = x.view(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        features.append(patch_feat)

        for i, layer in enumerate(self.layers):
            x = layer(x)

            if i < self.num_layers - 1:
                H, W = (self.patches_resolution[0] // (2 ** (i + 1)),
                        self.patches_resolution[1] // (2 ** (i + 1)))
                feat_2d = x.view(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
                features.append(feat_2d)

        x = self.norm(x)
        return x, features

    def forward_encoder_only(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)  # [B, N, C]

        global_features = self.global_pool(x.transpose(1, 2)).squeeze(-1)

        return global_features

    def forward(self, x, encoder_only=False, return_aux=True):

        if encoder_only:
            return self.forward_encoder_only(x)

        encoded_features, skip_features = self.forward_encoder(x)
        B = x.shape[0]

        # 将编码特征转换为2D
        H_final = self.patches_resolution[0] // (2 ** (self.num_layers - 1))
        W_final = self.patches_resolution[1] // (2 ** (self.num_layers - 1))
        x = encoded_features.view(B, H_final, W_final, -1).permute(0, 3, 1, 2).contiguous()

        decoder_outputs = []
        aux_outputs = []

        for i, decoder_block in enumerate(self.decoder_blocks):
            if i < 3:
                skip_idx = len(skip_features) - 2 - i  # 2, 1, 0
                skip_feat = skip_features[skip_idx]
            else:
                skip_feat = None

            x = decoder_block(x, skip_feat)
            decoder_outputs.append(x)

            if (self.deep_supervision and i < len(self.aux_heads) and
                    return_aux and i < 3):
                aux_out = self.aux_heads[i](x)
                aux_out = F.interpolate(aux_out, size=(128, 128),
                                        mode='bilinear', align_corners=False)
                aux_outputs.append(aux_out)

        main_output = self.final_conv(x)

        if return_aux and self.deep_supervision:
            return main_output, aux_outputs
        else:
            return main_output


class FocalLoss(nn.Module):

    def __init__(self, alpha=1, gamma=2, num_classes=4):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.num_classes = num_classes

    def forward(self, pred, target):
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class DiceLoss(nn.Module):

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.softmax(pred, dim=1)
        target_one_hot = F.one_hot(target, num_classes=pred.shape[1]).permute(0, 3, 1, 2).float()

        intersection = (pred * target_one_hot).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))

        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


class BoundaryLoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)

    def forward(self, pred, target):
        device = pred.device
        self.sobel_x = self.sobel_x.to(device)
        self.sobel_y = self.sobel_y.to(device)

        pred_soft = torch.softmax(pred, dim=1)
        target_one_hot = F.one_hot(target, num_classes=pred.shape[1]).permute(0, 3, 1, 2).float()

        boundary_loss = 0
        for c in range(pred.shape[1]):
            # 计算边界
            pred_grad_x = F.conv2d(pred_soft[:, c:c + 1], self.sobel_x, padding=1)
            pred_grad_y = F.conv2d(pred_soft[:, c:c + 1], self.sobel_y, padding=1)
            pred_boundary = torch.sqrt(pred_grad_x ** 2 + pred_grad_y ** 2)

            target_grad_x = F.conv2d(target_one_hot[:, c:c + 1], self.sobel_x, padding=1)
            target_grad_y = F.conv2d(target_one_hot[:, c:c + 1], self.sobel_y, padding=1)
            target_boundary = torch.sqrt(target_grad_x ** 2 + target_grad_y ** 2)

            boundary_loss += F.mse_loss(pred_boundary, target_boundary)

        return boundary_loss / pred.shape[1]


class CombinedLoss(nn.Module):

    def __init__(self, num_classes=4, alpha_focal=1.0, gamma_focal=2.0,
                 weight_ce=1.0, weight_dice=1.0, weight_focal=1.0, weight_boundary=0.5):
        super().__init__()
        self.focal_loss = FocalLoss(alpha_focal, gamma_focal, num_classes)
        self.dice_loss = DiceLoss()
        self.boundary_loss = BoundaryLoss()
        self.weight_ce = weight_ce
        self.weight_dice = weight_dice
        self.weight_focal = weight_focal
        self.weight_boundary = weight_boundary

    def forward(self, pred, target):
        ce_loss = F.cross_entropy(pred, target)
        dice_loss = self.dice_loss(pred, target)
        focal_loss = self.focal_loss(pred, target)
        boundary_loss = self.boundary_loss(pred, target)

        # 组合损失
        total_loss = (self.weight_ce * ce_loss +
                      self.weight_dice * dice_loss +
                      self.weight_focal * focal_loss +
                      self.weight_boundary * boundary_loss)

        return total_loss, {
            'ce_loss': ce_loss.item(),
            'dice_loss': dice_loss.item(),
            'focal_loss': focal_loss.item(),
            'boundary_loss': boundary_loss.item(),
            'total_loss': total_loss.item()
        }


def advanced_combined_loss(main_pred, aux_preds, target, aux_weights=[0.4, 0.3, 0.2]):
    loss_fn = CombinedLoss(num_classes=4)

    main_loss, main_metrics = loss_fn(main_pred, target)

    # 辅助损失
    aux_loss = 0
    aux_metrics = []
    for aux_pred, weight in zip(aux_preds, aux_weights):
        aux_l, aux_m = loss_fn(aux_pred, target)
        aux_loss += weight * aux_l
        aux_metrics.append(aux_m)

    total_loss = main_loss + aux_loss

    return total_loss, main_loss, aux_loss, main_metrics, aux_metrics


class PolyLRScheduler:

    def __init__(self, optimizer, max_epochs, power=0.9):
        self.optimizer = optimizer
        self.max_epochs = max_epochs
        self.power = power
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]

    def step(self, epoch):
        factor = (1 - epoch / self.max_epochs) ** self.power
        for i, param_group in enumerate(self.optimizer.param_groups):
            param_group['lr'] = self.base_lrs[i] * factor


class EarlyStopping:

    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


def calculate_metrics(pred, target, num_classes=4):
    pred_labels = torch.argmax(pred, dim=1)

    metrics = {}

    accuracy = (pred_labels == target).float().mean()
    metrics['accuracy'] = accuracy.item()

    pred_soft = torch.softmax(pred, dim=1)
    dice_scores = []

    for c in range(num_classes):
        pred_c = (pred_labels == c).float()
        target_c = (target == c).float()

        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()

        if union > 0:
            dice = (2. * intersection) / union
            dice_scores.append(dice.item())
        else:
            dice_scores.append(0.0)

    metrics['dice_per_class'] = dice_scores
    metrics['mean_dice'] = sum(dice_scores) / len(dice_scores)

    return metrics


def test_model():
    # 创建改进模型
    model = SwinSegNet(
        img_size=128,
        patch_size=4,
        in_chans=1,
        num_classes=4,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=4,
        drop_rate=0.1,
        attn_drop_rate=0.1,
        drop_path_rate=0.2,
        deep_supervision=True,
        use_attention=True,
        use_aspp=True,
        use_multiscale_fusion=False
    )

    x = torch.randn(2, 1, 128, 128)
    target = torch.randint(0, 4, (2, 128, 128))

    model.eval()
    with torch.no_grad():

        encoder_features = model(x, encoder_only=True)

        # 测试深监督模式
        main_output, aux_outputs = model(x, encoder_only=False, return_aux=True)
        print("main_output:", main_output.shape)
        for i, aux_out in enumerate(aux_outputs):
            print("aux_out:", aux_out.shape)

    model.train()
    main_output, aux_outputs = model(x, encoder_only=False, return_aux=True)
    total_loss, main_loss, aux_loss, main_metrics, aux_metrics = advanced_combined_loss(
        main_output, aux_outputs, target
    )

    print(f"total_loss: {total_loss.item():.4f}")
    print(f"main_loss: {main_loss.item():.4f}")
    print(f"aux_loss: {aux_loss.item():.4f}")
    print(f"main_metrics: {main_metrics}")

    with torch.no_grad():
        metrics = calculate_metrics(main_output, target)

    print(f"accuracy: {metrics['accuracy']:.4f}")
    print(f"mean_dice: {metrics['mean_dice']:.4f}")
    print(f"dice_per_class: {metrics['dice_per_class']}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"total_params: {total_params:,}")
    print(f"trainable_params: {trainable_params:,}")

    projection_head = nn.Sequential(
        nn.Linear(model.encoder_final_dim, 2048),
        nn.ReLU(),
        nn.Linear(2048, 256)
    )

    with torch.no_grad():
        projected_features = projection_head(encoder_features)
        print("projected_features:", projected_features.shape)

    return model


if __name__ == "__main__":

    model = test_model()