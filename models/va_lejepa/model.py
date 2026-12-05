import copy
import logging
from contextlib import nullcontext
import torch
from torch import nn
from models.video_lejepa import Projector, LeJEPALoss
from models.video_lejepa.encoder import build_encoder
from models.audio_lejepa import AudioLeEncoder
from .encoders import video_token_output, audio_token_output
from .temporal_alignment import align_audio_to_video
from .fusion_base import BRIDGE_REGISTRY, ModalityInputAdapters, ConcatTransformerFusion
from .multilayer import (
    LayerWeightedMix, DynamicSpatialQueryCompressor, VADAwareAudioQueryCompressor, extract_paired_multilayer,
)
from .fusion_v2 import BiCrossBottleneckFusion
from .pretrain_v2 import VALeJEPAV2Modules, VABranchLossV2, sample_av_interleaved_mask
from .physical_priors import extract_bin_prosody, compute_landmark_targets, compute_pixel_motion_energy
from .checkpoint import load_video_encoder_init, load_audio_encoder_init

LOGGER = logging.getLogger(__name__)
SUPPORTED_BRIDGES = set(BRIDGE_REGISTRY) | {'bicross_bottleneck'}


class MultiLayerInputAdapter(nn.Module):
    """Read-only multi-layer weighting + facial/audio query compressors for v2 fusion."""

    def __init__(self, video_dim, audio_dim, common_dim, cfg):
        super().__init__()
        self.video_layers = tuple(int(i) for i in cfg.get('video_out_layers', [7, 11, 15, 19, 23]))
        self.audio_layers = tuple(int(i) for i in cfg.get('audio_out_layers', [0, 2, 4, 6, 8]))
        self.video_mix = LayerWeightedMix(len(self.video_layers), video_dim)
        self.audio_mix = LayerWeightedMix(len(self.audio_layers), audio_dim)
        coord_scale = float(cfg.get('coord_scale', 10.0))
        self.video_comp = DynamicSpatialQueryCompressor(
            in_dim=video_dim, out_dim=common_dim,
            num_queries=int(cfg.get('video_queries', 4)),
            nhead=int(cfg.get('spatial_nhead', 8)),
            use_dynamic_delta=bool(cfg.get('use_dynamic_delta', True)),
            use_spatial_prior=bool(cfg.get('use_spatial_prior', True)),
            coord_scale=coord_scale,
        )
        self.audio_comp = VADAwareAudioQueryCompressor(
            in_dim=audio_dim, out_dim=common_dim,
            num_queries=int(cfg.get('audio_queries', 2)),
            use_vad_bias=bool(cfg.get('use_vad_bias', True)),
            coord_scale=coord_scale,
        )


class VALeJEPA(nn.Module):
    def __init__(self, video_encoder, audio_encoder, fusion_cfg, sample_rate=16000, audio_checkpointing=True, batch_local_views=False, group_by_lengths=True):
        super().__init__()
        self.video_encoder, self.audio_encoder = video_encoder, audio_encoder
        self.sample_rate = int(sample_rate)
        self.audio_checkpointing = audio_checkpointing
        self.batch_local_views = bool(batch_local_views)
        self.group_by_lengths = bool(group_by_lengths)
        enabled = fusion_cfg.get('enabled', ['feature'])
        self.enabled_modes = [enabled] if isinstance(enabled, str) else list(enabled)
        if not self.enabled_modes or len(set(self.enabled_modes)) != len(self.enabled_modes) or set(self.enabled_modes) - {'early', 'feature', 'late'}:
            raise ValueError('fusion.enabled must contain unique early/feature/late modes')
        self.bridge = str(fusion_cfg.get('bridge', 'concat_transformer'))
        if self.bridge not in SUPPORTED_BRIDGES:
            raise ValueError(f'unsupported fusion bridge {self.bridge!r}')
        if not fusion_cfg.get('modality_embedding', True) or not fusion_cfg.get('fuse_token', True):
            raise ValueError('modality embeddings and FUSE token are required')
        if fusion_cfg.get('temporal_embedding', 'sincos') != 'sincos':
            raise ValueError('v1 requires sincos temporal embeddings')
        self.common_dim = int(fusion_cfg.get('common_dim', 768))
        self.input_adapters, self.fusion_adapters, self.loss_projectors = nn.ModuleDict(), nn.ModuleDict(), nn.ModuleDict()
        self.loss_weights = {}
        for mode in self.enabled_modes:
            cfg = fusion_cfg.get(mode, {})
            if self.bridge == 'bicross_bottleneck':
                self.input_adapters[mode] = MultiLayerInputAdapter(
                    video_encoder.embed_dim, audio_encoder.embed_dim, self.common_dim,
                    {**fusion_cfg.get('input_adapter', {}), **cfg},
                )
                self.fusion_adapters[mode] = BiCrossBottleneckFusion(self.common_dim, cfg)
            else:
                self.input_adapters[mode] = ModalityInputAdapters(video_encoder.embed_dim, audio_encoder.embed_dim,
                    self.common_dim, int(fusion_cfg.get('input_adapter', {}).get('hidden_dim', 2 * self.common_dim)))
                self.fusion_adapters[mode] = ConcatTransformerFusion(mode, self.common_dim, cfg)
                # LayerNorm supports the hardware calibration batch=1; projector implementation is shared.
                self.loss_projectors[mode] = Projector(self.common_dim, int(fusion_cfg.get('projector_hidden_dim', 2048)),
                    int(fusion_cfg.get('projection_dim', 256)), norm_layer=nn.LayerNorm)
            self.loss_weights[mode] = float(cfg.get('loss_weight', 1))
        if any(weight < 0 for weight in self.loss_weights.values()) or not any(self.loss_weights.values()):
            raise ValueError('branch loss weights must be nonnegative with at least one positive')
        self.v2_pretrain = None
        if self.bridge == 'bicross_bottleneck':
            first_cfg = fusion_cfg.get(self.enabled_modes[0], {})
            in_cfg = {**fusion_cfg.get('input_adapter', {}), **first_cfg}
            self.v2_pretrain = VALeJEPAV2Modules(
                common_dim=self.common_dim,
                proj_dim=int(fusion_cfg.get('projection_dim', 256)),
                pred_dim=int(fusion_cfg.get('predictor_dim', 512)),
                pred_depth=int(fusion_cfg.get('predictor_depth', 4)),
                num_latents=int(first_cfg.get('num_latents', 8)),
                v_layers=len(in_cfg.get('video_out_layers', [7, 11, 15, 19, 23])),
                a_layers=len(in_cfg.get('audio_out_layers', [0, 2, 4, 6, 8])),
                v_enc_dim=video_encoder.embed_dim,
                a_enc_dim=audio_encoder.embed_dim,
            )
        self.initialization_report = {}

    def train(self, mode=True):
        super().train(mode)
        for encoder in (self.video_encoder, self.audio_encoder):
            if not any(p.requires_grad for p in encoder.parameters()):
                encoder.eval()
        return self

    def encode_view(self, view, return_alignment=False, timing=None, return_dict=False, mask_spec=None):
        lengths = view.get('video_lengths')
        if lengths is None or not self.group_by_lengths or self.bridge == 'bicross_bottleneck':
            return self._encode_valid_view(view, return_alignment, timing, return_dict=return_dict, mask_spec=mask_spec)
        if lengths.ndim != 1 or lengths.shape[0] != view['video'].shape[0]:
            raise ValueError('video_lengths must be [B]')
        if (lengths < 1).any() or (lengths > view['video'].shape[2]).any():
            raise ValueError('invalid video_lengths')
        results, alignments, indices = [], [], []
        audio_lengths = view['audio_lengths']
        if (audio_lengths < 1).any() or (audio_lengths > view['audio'].shape[1]).any():
            raise ValueError('invalid audio_lengths')
        groups = torch.stack((lengths, audio_lengths), dim=1).unique(dim=0, sorted=True)
        for length, audio_length in groups.tolist():
            ids = torch.where((lengths == length) & (audio_lengths == audio_length))[0]
            cropped = {key: value.index_select(0, ids) for key, value in view.items()}
            cropped['video'] = cropped['video'][:, :, :length]
            for key in ('video_frame_times', 'video_frame_indices', 'video_padding_mask'):
                if key in cropped:
                    cropped[key] = cropped[key][:, :length]
            cropped['audio'] = cropped['audio'][:, :audio_length]
            if 'audio_padding_mask' in cropped:
                cropped['audio_padding_mask'] = cropped['audio_padding_mask'][:, :audio_length]
            output = self._encode_valid_view(cropped, return_alignment, timing)
            if return_alignment:
                output, alignment = output
                alignments.append((ids, alignment))
            results.append(output)
            indices.append(ids)
        order = torch.cat(indices).argsort()
        representations = {mode: torch.cat([result[mode] for result in results], 0)[order]
                           for mode in self.enabled_modes}
        if return_alignment:
            alignment = alignments[0][1] if len(alignments) == 1 else alignments
            return representations, alignment
        return representations

    def _encode_bicross(self, view, timing=None, return_dict=False, mask_spec=None):
        phase = timing.phase if timing is not None else lambda name: nullcontext()
        first_adapter = self.input_adapters[self.enabled_modes[0]]
        v_view = view
        pre_audio_mask = None
        if mask_spec is not None:
            v_drop = mask_spec.get('v_frame_mask')
            drop_v = mask_spec.get('drop_v')
            if v_drop is not None or drop_v is not None:
                v_m = torch.zeros_like(view['video_padding_mask'])
                if v_drop is not None:
                    v_m = v_m | v_drop
                if drop_v is not None:
                    v_m = v_m | drop_v[:, None]
                v_view = dict(view)
                v_view['video'] = view['video'].masked_fill(v_m[:, None, :, None, None], 0.0)
            pre_audio_mask = mask_spec.get('pre_audio_token_mask')

        with phase('encoders'):
            ml = extract_paired_multilayer(
                self.video_encoder, self.audio_encoder, v_view, self.sample_rate,
                video_layers=first_adapter.video_layers, audio_layers=first_adapter.audio_layers,
                audio_checkpointing=self.audio_checkpointing, pre_audio_mask=pre_audio_mask,
            )
        with phase('alignment'):
            aligned = align_audio_to_video(
                ml['v_last'], ml['a_last'],
                torch.zeros_like(view['start_time'], dtype=torch.float64),
                (view['end_time'] - view['start_time']).double(),
            )
            bin_centers = ((aligned.bin_edges[:, 1:] + aligned.bin_edges[:, :-1]) * 0.5 - aligned.bin_edges[:, :1]).float()

        representations = {}
        with phase('fusion'):
            for mode in self.enabled_modes:
                adapter = self.input_adapters[mode]
                v_tok_mix = adapter.video_mix(ml['v_tok_layers'])
                a_tok_mix = adapter.audio_mix(ml['a_tok_layers'])
                v_invalid = ml['v_last'].padding_mask
                if mask_spec is not None:
                    if mask_spec.get('v_frame_mask') is not None:
                        v_invalid = v_invalid | mask_spec['v_frame_mask']
                    if mask_spec.get('drop_v') is not None:
                        v_invalid = v_invalid | mask_spec['drop_v'][:, None]
                v_q, v_frame, v_attn, v_motion = adapter.video_comp(v_tok_mix, v_invalid)
                a_q, a_frame, a_bin_pad = adapter.audio_comp(
                    a_tok_mix, aligned.assignment, aligned.bin_edges, ml['a_last'].token_times, ml['a_vad'],
                )
                a_invalid = a_bin_pad
                if mask_spec is not None:
                    if mask_spec.get('a_bin_mask') is not None:
                        a_invalid = a_invalid | mask_spec['a_bin_mask']
                    if mask_spec.get('drop_a') is not None:
                        a_invalid = a_invalid | mask_spec['drop_a'][:, None]
                fused = self.fusion_adapters[mode](
                    v_q, a_q, bin_centers=bin_centers, v_mask=v_invalid, a_mask=a_invalid,
                    v_bypass={'frame': v_frame}, a_bypass={'frame': a_frame},
                    v_spatial_attn=v_attn, v_motion_map=v_motion,
                )
                fused['bin_edges'] = aligned.bin_edges
                fused['v_tok_layers'] = ml['v_tok_layers']
                fused['a_tok_layers'] = ml['a_tok_layers']
                representations[mode] = fused if return_dict else fused['pooled']
        return representations, aligned

    def _encode_valid_view(self, view, return_alignment=False, timing=None, return_dict=False, mask_spec=None):
        if self.bridge == 'bicross_bottleneck':
            representations, aligned = self._encode_bicross(view, timing=timing, return_dict=return_dict, mask_spec=mask_spec)
            return (representations, aligned) if return_alignment else representations
        phase = timing.phase if timing is not None else lambda name: nullcontext()
        with phase('video_encoder'):
            video = video_token_output(self.video_encoder, view)
        with phase('audio_encoder'):
            audio = audio_token_output(self.audio_encoder, view, self.sample_rate, self.audio_checkpointing)
        with phase('alignment'):
            aligned = align_audio_to_video(video, audio, torch.zeros_like(view['start_time'], dtype=torch.float64),
                                           (view['end_time'] - view['start_time']).double())
        with phase('fusion'):
            representations = {mode: self.fusion_adapters[mode](aligned, self.input_adapters[mode]) for mode in self.enabled_modes}
        return (representations, aligned) if return_alignment else representations

    def forward_v2(self, batch, timing=None, teacher_model=None, init_encoders=None, pretrain_cfg=None):
        pretrain_cfg = pretrain_cfg or {}
        mode = self.enabled_modes[0]
        t_mod = teacher_model if teacher_model is not None else self
        glob = batch['global']
        local = batch['local']
        count = local['video'].shape[1] if local['video'].ndim >= 2 else 0
        proj_dim = self.v2_pretrain.proj_dim

        # 1. Target branch (EMA teacher or online stop-grad).
        with torch.no_grad():
            t_reps, t_aligned = t_mod._encode_bicross(glob, return_dict=True)
            t_glob = t_reps[mode]
            target_v = torch.nn.functional.layer_norm(t_mod.v2_pretrain.proj_v(t_glob['video_tokens']), (proj_dim,))
            target_a = torch.nn.functional.layer_norm(t_mod.v2_pretrain.proj_a(t_glob['audio_tokens']), (proj_dim,))
            target_m = torch.nn.functional.layer_norm(t_mod.v2_pretrain.proj_m(t_glob['latents']), (proj_dim,))
            prosody_target = extract_bin_prosody(
                glob['audio'], glob['audio_lengths'], t_glob['bin_edges'], self.sample_rate,
                video_padding_mask=glob['video_padding_mask'],
            )
            face_geom_target, lmk_valid, lmk_mot = compute_landmark_targets(
                glob.get('landmarks'), glob.get('has_landmark'), t_glob['valid_masks']['video'],
            )
            pix_mot = compute_pixel_motion_energy(glob['video'])
            v_weight = torch.where(lmk_valid, lmk_mot, pix_mot) if lmk_mot is not None else pix_mot

            target_locs = []
            if count:
                b_sz = glob['video'].shape[0]
                flat_loc = {key: value.flatten(0, 1) for key, value in local.items()}
                t_loc_all = t_mod._encode_bicross(flat_loc, return_dict=True)[0][mode]
                t_loc_proj = torch.nn.functional.layer_norm(
                    t_mod.v2_pretrain.proj_m(t_loc_all['latents']).mean(dim=1), (proj_dim,)
                ).reshape(b_sz, count, proj_dim)
                target_locs = [t_loc_proj[:, k] for k in range(count)]

        # 2. Pre-encoder non-leaking interleaved span mask + modality dropout.
        use_motion_mask = bool(pretrain_cfg.get('use_motion_mask', True))
        use_vad_mask = bool(pretrain_cfg.get('use_vad_mask', True))
        mask_spec = sample_av_interleaved_mask(
            glob['video_padding_mask'], ~t_glob['valid_masks']['audio'], t_aligned.assignment,
            v_weight=v_weight if use_motion_mask else None,
            a_weight=prosody_target[..., -1] if use_vad_mask else None,
            p_interleaved=float(pretrain_cfg.get('p_interleaved', 0.55)),
            p_drop_v=float(pretrain_cfg.get('p_drop_v', 0.20)),
            p_drop_a=float(pretrain_cfg.get('p_drop_a', 0.20)),
            span_ratio=tuple(pretrain_cfg.get('span_ratio', (0.40, 0.55))),
        )
        ctx_reps, _ = self._encode_bicross(glob, timing=timing, return_dict=True, mask_spec=mask_spec)
        ctx = ctx_reps[mode]

        # 3. Cross-modal & temporal masked token prediction.
        pred_v, pred_a = self.v2_pretrain.predictor.predict_masked_tokens(
            ctx['video_tokens'], ctx['audio_tokens'], ctx['latents'], ctx['bin_centers'],
            mask_spec['v_target_eval_mask'], mask_spec['a_target_eval_mask'],
            glob['video_padding_mask'], ~t_glob['valid_masks']['audio'],
        )

        # 4. Conditional Global <-> Local prediction.
        z_ctx_m = self.v2_pretrain.proj_m(ctx['latents'])
        glob_start = glob['start_time'].float()
        glob_dur = (glob['end_time'] - glob['start_time']).float().clamp_min(1e-3)
        gl_valid_mask = glob_dur >= 1.0
        z_loc_m, pred_glob_from_loc, pred_loc_from_glob = [], [], []
        if count:
            b_sz = glob['video'].shape[0]
            flat_loc = {key: value.flatten(0, 1) for key, value in local.items()}
            loc_all = self._encode_bicross(flat_loc, timing=timing, return_dict=True)[0][mode]
            loc_latents = loc_all['latents'].reshape(b_sz, count, *loc_all['latents'].shape[1:])
            loc_proj = self.v2_pretrain.proj_m(loc_all['latents']).reshape(b_sz, count, loc_latents.shape[2], proj_dim)
            for k in range(count):
                z_loc_m.append(loc_proj[:, k])
                l_start = local['start_time'][:, k].float()
                l_end = local['end_time'][:, k].float()
                rel_span = torch.stack((
                    (l_start - glob_start) / glob_dur,
                    (l_end - glob_start) / glob_dur,
                    (l_end - l_start) / glob_dur,
                ), dim=-1).clamp(-1.0, 2.0)
                pred_glob_from_loc.append(self.v2_pretrain.predictor.predict_global_from_local(loc_latents[:, k], rel_span))
                pred_loc_from_glob.append(self.v2_pretrain.predictor.predict_local_from_global(ctx['latents'], rel_span))

        z_tok_v = self.v2_pretrain.proj_v(ctx['video_tokens'])
        z_tok_a = self.v2_pretrain.proj_a(ctx['audio_tokens'])

        # 5. Optional frozen initial-encoder anchor on unmasked valid frames (Stage 2+).
        anchor_pack = None
        if init_encoders is not None:
            init_v, init_a = init_encoders
            adapter = self.input_adapters[mode]
            b_sub = max(1, glob['video'].shape[0] // 2)
            v_keep = ctx['valid_masks']['video'][:b_sub]
            a_unmasked = (~mask_spec['pre_audio_token_mask'][:b_sub]) & (~t_aligned.audio.padding_mask[:b_sub])
            if v_keep.any() and a_unmasked.any():
                sub_v_mask = mask_spec['v_frame_mask'][:b_sub] | mask_spec['drop_v'][:b_sub, None]
                sub_video = glob['video'][:b_sub].masked_fill(sub_v_mask[:, None, :, None, None], 0.0)
                sub_audio = glob['audio'][:b_sub]
                sub_audio_len = glob['audio_lengths'][:b_sub]
                sub_pre_a_mask = mask_spec['pre_audio_token_mask'][:b_sub]
                with torch.no_grad():
                    from .multilayer import extract_video_multilayers, extract_audio_multilayers
                    ref_v_all = extract_video_multilayers(init_v, sub_video, adapter.video_layers)
                    ref_a_all, _ = extract_audio_multilayers(
                        init_a, sub_audio, sub_audio_len, adapter.audio_layers, pre_mask=sub_pre_a_mask,
                    )
                t_v = glob['video'].shape[2]
                extra_cnt = self.audio_encoder.backbone.num_extra_tokens
                cur_v = [l[:b_sub].mean(dim=2)[v_keep] for l in ctx['v_tok_layers']]
                ref_v = [l[:, 1:].reshape(b_sub, t_v, -1, l.shape[-1]).mean(dim=2)[v_keep] for l in ref_v_all]
                cur_a = [l[:b_sub][a_unmasked] for l in ctx['a_tok_layers']]
                ref_a = [l[:, extra_cnt:][a_unmasked] for l in ref_a_all]
                aligned_v = [proj(torch.nn.functional.layer_norm(c, (c.shape[-1],))) for c, proj in zip(cur_v, self.v2_pretrain.anchor_v)]
                aligned_a = [proj(torch.nn.functional.layer_norm(c, (c.shape[-1],))) for c, proj in zip(cur_a, self.v2_pretrain.anchor_a)]
                anchor_pack = dict(cur_v=cur_v, aligned_v=aligned_v, init_v=ref_v, cur_a=cur_a, aligned_a=aligned_a, init_a=ref_a)

        return dict(
            pred_v=pred_v, pred_a=pred_a, target_v=target_v, target_a=target_a, mask_spec=mask_spec,
            z_ctx_m=z_ctx_m, z_loc_m=z_loc_m, target_m=target_m, target_locs=target_locs,
            pred_glob_from_loc=pred_glob_from_loc, pred_loc_from_glob=pred_loc_from_glob,
            gl_valid_mask=gl_valid_mask, z_tok_v=z_tok_v, z_tok_a=z_tok_a,
            valid_masks=ctx['valid_masks'], anchor_pack=anchor_pack,
            face_geom_pred=ctx['face_geom_pred'], face_geom_target=face_geom_target, lmk_valid=lmk_valid,
            prosody_pred=ctx['prosody_pred'], prosody_target=prosody_target,
            v_spatial_attn=ctx['v_spatial_attn'],
        )

    def forward(self, batch, timing=None, teacher_model=None, init_encoders=None, pretrain_cfg=None):
        if self.bridge == 'bicross_bottleneck':
            return self.forward_v2(batch, timing=timing, teacher_model=teacher_model,
                                   init_encoders=init_encoders, pretrain_cfg=pretrain_cfg)
        # Fusion branches reuse each encoder execution; batching locals keeps
        # their real lengths and sample/view order unchanged.
        representations = [self.encode_view(batch['global'], timing=timing)]
        local = batch['local']
        batch_size, count = local['video'].shape[:2]
        if self.batch_local_views and count:
            encoded = self.encode_view({key: value.flatten(0, 1) for key, value in local.items()}, timing=timing)
            encoded = {mode: value.reshape(batch_size, count, -1) for mode, value in encoded.items()}
            representations.extend({mode: value[:, k] for mode, value in encoded.items()} for k in range(count))
        else:
            for k in range(count):
                representations.append(self.encode_view({key: value[:, k] for key, value in local.items()}, timing=timing))
        output = {}
        with timing.phase('projector') if timing is not None else nullcontext():
            for mode in self.enabled_modes:
                z = self.loss_projectors[mode](torch.stack([rep[mode] for rep in representations], 1))
                output[mode] = {'global': z[:, :1], 'local': z[:, 1:]}
        return output


class VABranchLoss(nn.Module):
    def __init__(self, model, cfg):
        super().__init__()
        aux = cfg.get('auxiliary', {})
        if aux.get('video_lejepa_weight', 0) or aux.get('audio_lejepa_weight', 0):
            raise ValueError('v1 auxiliary loss requires separately initialized unimodal projectors and is not implemented')
        self.weights = dict(model.loss_weights)
        self.criteria = nn.ModuleDict()
        for mode in model.enabled_modes:
            sigreg = {**cfg.get('sigreg', {}), **cfg.get('branches', {}).get(mode, {}).get('sigreg', {})}
            self.criteria[mode] = LeJEPALoss(sigreg_weight=sigreg.get('weight', .02),
                knots=sigreg.get('knots', 17), num_proj=sigreg.get('num_proj', 1024),
                normalize_by_n=sigreg.get('normalize_by_n', False))

    def forward(self, output):
        losses = {}
        for mode, value in output.items():
            embeddings = torch.cat((value['global'], value['local']), 1).float()
            # Keep ECF/cos/sin integration in float32 even inside the trainer's AMP region.
            with torch.autocast(embeddings.device.type, enabled=False):
                losses[mode] = self.criteria[mode](embeddings)
        return {'loss': sum(self.weights[mode] * value['loss'] for mode, value in losses.items()), 'branches': losses}


def build_va_lejepa(model_cfg, data_cfg, initialize=True):
    cfg = copy.deepcopy(model_cfg)
    video_cfg, audio_cfg = cfg['video'], cfg['audio']
    if cfg.get('modality_dropout', {}).get('enabled', False):
        raise ValueError('modality dropout is a future extension')
    if video_cfg.get('tubelet_size', 1) != 1 or video_cfg.get('token_drop_rate', 0) != 0 or video_cfg.get('attn_mode', 'block_causal') != 'block_causal':
        raise ValueError('VA video requires tubelet=1, dense tokens, block_causal')
    video = build_encoder(model_name=video_cfg.get('name', 'vit_large'),
        img_size=int(data_cfg.get('video_global_size', 112)), num_frames=int(data_cfg.get('video_frames_global', 48)),
        patch_size=int(video_cfg.get('patch_size', 16)), tubelet_size=1, token_drop_rate=0,
        attn_mode='block_causal', use_rope=video_cfg.get('use_rope', True), use_sdpa=video_cfg.get('use_sdpa', True),
        use_activation_checkpointing=video_cfg.get('use_activation_checkpointing', True))
    assert video.use_cls_token
    seconds = float(data_cfg.get('global_seconds', 6))
    audio_cfg['audio'] = dict(sample_rate=int(data_cfg.get('sample_rate', 16000)), process_seconds=seconds, max_process_seconds=seconds)
    audio = AudioLeEncoder(audio_cfg)
    model = VALeJEPA(video, audio, cfg['fusion'], sample_rate=audio_cfg['audio']['sample_rate'],
                     audio_checkpointing=cfg.get('audio_gradient_checkpointing', True),
                     batch_local_views=cfg.get('batch_local_views', False),
                     group_by_lengths=data_cfg.get('group_by_lengths', True))
    for module, frozen in ((video, video_cfg.get('freeze', False)), (audio, audio_cfg.get('freeze', False))):
        if frozen:
            module.requires_grad_(False)
    if initialize:
        model.initialization_report = {'video': load_video_encoder_init(video, video_cfg), 'audio': load_audio_encoder_init(audio, audio_cfg)}
    LOGGER.info('VA actual encoders: video=%s dim=%d CLS=%s frames=%d size=%d patch=%d tubelet=1 drop=0; audio dim=%d sr=%d max_seconds=%s',
        video_cfg.get('name', 'vit_large'), video.embed_dim, video.use_cls_token, video.num_frames,
        data_cfg.get('video_global_size', 112), video.patch_size, audio.embed_dim, model.sample_rate, seconds)
    return model
