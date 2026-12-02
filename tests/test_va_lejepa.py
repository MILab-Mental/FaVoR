import copy
import csv
import itertools
import random
from pathlib import Path
import pytest
import torch
from torch import nn
from models.video_jepa.vision_transformer import VisionTransformer
from models.audio_lejepa import AudioLeEncoder
from models.va_lejepa import VALeJEPA, VABranchLoss, load_video_encoder_init, load_audio_encoder_init, save_checkpoint, load_checkpoint, cnn_geometry
from models.va_lejepa.temporal_alignment import video_bin_edges, align_audio_to_video
from models.va_lejepa.temporal_types import TemporalTokenOutput
from models.va_lejepa.encoders import video_token_output
from models.va_lejepa.pretrain_v2 import GPUTeacherEMA
from datasets.va_lejepa.va_manifest import read_manifest
from datasets.va_lejepa.manifest_tools import convert
from datasets.va_lejepa.av_decoder import validate_sync
from datasets.va_lejepa.sync_preflight import prepare_sync_metadata
from datasets.va_lejepa.av_time_sampler import AVTimeSampler, frame_indices
from datasets.va_lejepa import VALeJEPADataset, collate_va_lejepa
from app.pretrain_va_lejepa.train import _optimizer, _schedule
from models.video_lejepa import ModelEMA


def tiny_audio():
    return {'audio':{'sample_rate':100,'process_seconds':2,'max_process_seconds':2},
        'backbone':{'mode':'emotion2vec','conv_pos_depth':1,'conv_pos_width':3,'conv_pos_groups':2,'prenet_depth':1,'num_extra_tokens':2},
        'extractor':{'conv_layers':[[8,4,2],[8,2,2]],'mode':'layer_norm'},
        'encoder':{'depth':1,'d_model':8,'nhead':2,'dim_feedforward':16,'dropout':0.,'attention_dropout':0.,'ffn_targets':True}}


def tiny_va(modes=('feature',)):
    video = VisionTransformer(img_size=16,patch_size=8,num_frames=4,tubelet_size=1,embed_dim=24,depth=1,num_heads=3,
                              use_rope=True,use_cls_token=True,token_drop_rate=0,attn_mode='block_causal')
    cfg = dict(enabled=list(modes),common_dim=12,projection_dim=6,projector_hidden_dim=16,input_adapter={'hidden_dim':16})
    for mode in modes:
        cfg[mode] = dict(depth=1,nhead=3,max_video_tokens_per_time=2,max_audio_tokens_per_time=2,gradient_checkpointing=True)
    return VALeJEPA(video,AudioLeEncoder(tiny_audio()),cfg,100,True)


def view(batch=2,frames=4,seconds=2.,start=0.):
    return dict(video=torch.randn(batch,3,frames,16,16),audio=torch.randn(batch,round(seconds*100)),
        audio_lengths=torch.full((batch,),round(seconds*100)),start_time=torch.full((batch,),start,dtype=torch.float64),
        end_time=torch.full((batch,),start+seconds,dtype=torch.float64),
        video_frame_times=(start+torch.arange(frames,dtype=torch.float64)*seconds/frames)[None].expand(batch,-1),
        video_frame_indices=torch.arange(frames)[None].expand(batch,-1),
        audio_sample_range=torch.tensor([round(start*100),round((start+seconds)*100)])[None].expand(batch,-1))


def batch_data(batch=2,locals_=2):
    global_ = view(batch)
    locals_list = [view(batch,2,1.,.25*k) for k in range(locals_)]
    return {'global':global_,'local':{k:torch.stack([v[k] for v in locals_list],1) for k in locals_list[0]}}


@pytest.mark.parametrize('modes',[combo for n in range(1,4) for combo in itertools.combinations(['early','feature','late'],n)])
def test_all_fusion_combinations_share_encoders_backward(modes):
    model = tiny_va(modes)
    counts={'video':0,'audio':0}
    def count(name):
        def hook(*args): counts[name]+=1
        return hook
    model.video_encoder.register_forward_hook(count('video'))
    model.audio_encoder.register_forward_hook(count('audio'))
    output=model(batch_data())
    assert set(output)==set(modes)
    assert counts=={'video':3,'audio':3}
    for value in output.values():
        assert value['global'].shape==(2,1,6) and value['local'].shape==(2,2,6)
    loss=VABranchLoss(model,{'sigreg':{'knots':5,'num_proj':8}})(output)['loss']
    loss.backward()
    for mode in modes:
        assert model.input_adapters[mode].video[0].weight.grad is not None
        assert model.input_adapters[mode].audio[0].weight.grad is not None
    assert model.video_encoder.patch_embed.proj.weight.grad.norm()>0
    assert model.audio_encoder.backbone.feature_extractor.conv_blocks[0].conv.weight.grad.norm()>0


def test_cnn_and_physical_bins_empty_padding():
    extractor=AudioLeEncoder(tiny_audio()).backbone.feature_extractor
    assert cnn_geometry(extractor)==(4,6,2.5)
    times=torch.tensor([[1.,1.2,1.6]],dtype=torch.float64)
    edges=video_bin_edges(times,torch.tensor([1.]),torch.tensor([2.]))
    assert torch.allclose(edges,torch.tensor([[1.,1.1,1.4,2.]],dtype=torch.float64))
    video=TemporalTokenOutput(torch.zeros(1,3,1,2),times,torch.zeros(1,3,dtype=torch.bool),torch.zeros(1,2),3,1)
    audio=TemporalTokenOutput(torch.tensor([[[2.,4.],[8.,10.],[100.,100.],[50.,50.]]]),
        torch.tensor([[1.05,1.1,1.5,2.]],dtype=torch.float64),torch.tensor([[False,False,True,False]]),torch.zeros(1,2),4)
    aligned=align_audio_to_video(video,audio,torch.tensor([1.]),torch.tensor([2.]))
    assert aligned.assignment.tolist()==[[0,1,-1,-1]]
    assert aligned.audio_counts.tolist()==[[1,1,0]]
    assert aligned.audio_padding_mask.tolist()==[[False,False,True]]
    assert aligned.audio_features[0,0].tolist()==[2.,4.]


def test_sequence_order_budget_and_mask_invariance():
    model=tiny_va(('early','feature','late')).eval()
    data=view()
    reps,aligned=model.encode_view(data,True)
    aligned.audio.padding_mask[:,1:]=True
    aligned.assignment[:,1:]=-1
    aligned.audio_features.zero_()
    aligned.audio_padding_mask[:]=True
    seq,mask=model.fusion_adapters['feature'].build_sequence(aligned,model.input_adapters['feature'])
    assert seq.shape==(2,9,12) and mask[:,2::2].all()
    seq,_=model.fusion_adapters['late'].build_sequence(aligned,model.input_adapters['late'])
    assert seq.shape==(2,3,12)
    seq,_=model.fusion_adapters['early'].build_sequence(aligned,model.input_adapters['early'])
    assert seq.shape[1]<=1+4*(2+2)
    before=model.fusion_adapters['early'](aligned,model.input_adapters['early'])
    aligned.audio.tokens[:,1:]=1e9
    after=model.fusion_adapters['early'](aligned,model.input_adapters['early'])
    assert torch.allclose(before,after)


def test_sparse_video_rejected_and_dense_shape():
    model=tiny_va()
    output=video_token_output(model.video_encoder,view())
    assert output.tokens.shape==(2,4,4,24)
    model.video_encoder.token_drop_rate=.95
    with pytest.raises(ValueError,match='sparse'):
        video_token_output(model.video_encoder,view())


@pytest.mark.parametrize('modality',['video','audio'])
@pytest.mark.parametrize('weight_source',['encoder','ema'])
def test_initialization_schema_prefix_target_and_ema(tmp_path,modality,weight_source):
    model=tiny_va()
    target=model.video_encoder if modality=='video' else model.audio_encoder.backbone
    prefix='encoder.' if modality=='video' else 'encoder.backbone.'
    state=copy.deepcopy(target.state_dict())
    shadow={f'module.{prefix}{k}':v+1 for k,v in state.items() if v.is_floating_point()}
    path=tmp_path/'init.pt'
    torch.save({'schema':f'favor.{modality}_lejepa.v1','encoder':state,'state_dict_ema':shadow},path)
    cfg={'init_source':f'{modality}_lejepa','weight_source':weight_source,f'{modality}_lejepa_checkpoint':str(path)}
    loader=load_video_encoder_init if modality=='video' else load_audio_encoder_init
    report=loader(model.video_encoder if modality=='video' else model.audio_encoder,cfg)
    assert report['loaded_ratio']==1
    key=next(k for k,v in state.items() if v.is_floating_point())
    assert torch.equal(target.state_dict()[key],state[key]+(1 if weight_source=='ema' else 0))
    torch.save({'schema':'wrong','encoder':state},path)
    with pytest.raises(ValueError,match='expected'):
        loader(model.video_encoder if modality=='video' else model.audio_encoder,cfg)
    torch.save({'schema':f'favor.{modality}_lejepa.v1','encoder':state,'state_dict_ema':{'bad.'+k:v for k,v in state.items()}},path)
    if weight_source=='ema':
        with pytest.raises(ValueError,match='prefix'):
            loader(model.video_encoder if modality=='video' else model.audio_encoder,cfg)


def test_raw_loader_routing(monkeypatch):
    import models.va_lejepa.checkpoint as cp
    calls=[]
    monkeypatch.setattr(cp,'load_vjepa_encoder',lambda *args:(calls.append('v') or {}))
    monkeypatch.setattr(cp,'load_emotion2vec_encoder',lambda *args:(calls.append('a') or {}))
    model=tiny_va()
    cp.load_video_encoder_init(model.video_encoder,{'init_source':'vjepa','vjepa_checkpoint':'v.pt'})
    cp.load_audio_encoder_init(model.audio_encoder,{'init_source':'emotion2vec','emotion2vec_checkpoint':'a.pt'})
    assert calls==['v','a']


def test_audio_jepa_backbone_initialization_is_complete(tmp_path):
    model = tiny_va()
    state = {key: value + 1 for key, value in model.audio_encoder.backbone.state_dict().items()}
    path = tmp_path / 'audio_jepa.pt'
    torch.save({'encoder': {'module.' + key: value for key, value in state.items()},
                'predictor': {'unused': torch.ones(1)}}, path)
    cfg = {'init_source': 'audio_jepa', 'audio_jepa_checkpoint': str(path)}
    report = load_audio_encoder_init(model.audio_encoder, cfg)
    assert report['loaded_ratio'] == 1.
    assert report['init_source'] == 'audio_jepa'
    for key, value in model.audio_encoder.backbone.state_dict().items():
        assert torch.equal(value, state[key])
    state.pop(next(iter(state)))
    torch.save({'encoder': state}, path)
    with pytest.raises(ValueError, match='incompatible AudioJEPA'):
        load_audio_encoder_init(model.audio_encoder, cfg)


def test_manifest_convert_spaces_and_reject_identity(tmp_path):
    legacy=tmp_path/'legacy.txt'
    legacy.write_text('/a space/x.mp4 /b space/x.wav 0\n/a/y.mp4 /b/z.wav 1\n')
    canonical=tmp_path/'canonical.csv'
    assert convert(legacy,canonical,tmp_path/'reject.csv')==(1,1)
    rows=read_manifest(canonical)
    assert rows[0]['source_id']=='x' and rows[0]['video_path']=='/a space/x.mp4'
    canonical.write_text(canonical.read_text().replace('/b space/x.wav','/b space/y.wav'))
    with pytest.raises(ValueError,match='identity'):
        read_manifest(canonical)


@pytest.mark.parametrize('field,value',[('duration',7.),('start',.2)])
def test_strict_sync_reject(field,value):
    video={'duration':6.,'start':0.,'sample_rate':0}
    audio={'duration':6.,'start':0.,'sample_rate':16000}
    audio[field]=value
    with pytest.raises(ValueError,match='mismatch'):
        validate_sync(video,audio,{'pair_id':'x'}, {})


def test_va_pair_filter_preserves_labels_and_reports_both_splits(tmp_path, monkeypatch):
    import csv
    from types import SimpleNamespace
    import datasets.va_lejepa.pair_filter as pair_filter

    def row(pair_id):
        return dict(pair_id=pair_id, audio_path=pair_id + '.wav', video_path=pair_id + '.mp4')

    train = SimpleNamespace(rows=[row('train-good'), row('train-bad')], labels=[1, 2])
    val = SimpleNamespace(rows=[row('val-bad'), row('val-good')], labels=[3, 4])
    monkeypatch.setattr(pair_filter, 'paired_media_readable', lambda r, **k: r['pair_id'].endswith('good'))
    report = tmp_path / 'filtered.csv'
    pair_filter.filter_paired_datasets((('train', train), ('validation', val)), report, workers=2)
    assert [r['pair_id'] for r in train.rows] == ['train-good'] and train.labels == [1]
    assert [r['pair_id'] for r in val.rows] == ['val-good'] and val.labels == [4]
    with report.open(newline='') as handle:
        assert [(r['split'], r['pair_id']) for r in csv.DictReader(handle)] == [
            ('train', 'train-bad'), ('validation', 'val-bad')]


def test_va_sync_preflight_checks_all_pairs_once_and_reuses_cache(tmp_path, monkeypatch):
    import json
    import datasets.va_lejepa.sync_preflight as preflight
    from types import SimpleNamespace

    rows = []
    for pair_id in ('train', 'val'):
        video, audio = tmp_path / f'{pair_id}.mp4', tmp_path / f'{pair_id}.wav'
        video.write_bytes(b'video')
        audio.write_bytes(b'audio')
        rows.append(dict(pair_id=pair_id, video_path=str(video), audio_path=str(audio)))
    datasets = (SimpleNamespace(rows=[rows[0]]), SimpleNamespace(rows=[rows[1]]))
    calls = []

    def check(row, sample_rate, sync_cfg, minimum_seconds):
        calls.append(row['pair_id'])
        return dict(signature=preflight._signature(row), video={'duration': 6.}, audio={'duration': 6.},
                    diagnostics={'duration_tolerance_seconds': .5, 'audio_shift_seconds': 0.})

    monkeypatch.setattr(preflight, '_check_pair', check)
    cache = tmp_path / 'new' / 'nested' / 'sync.json'
    assert not cache.exists()
    assert prepare_sync_metadata(datasets, {}, cache, workers=2) == 2
    assert cache.is_file()
    assert set(calls) == {'train', 'val'}
    assert all('_va_sync_metadata' in row for row in rows)
    prepare_sync_metadata(datasets, {}, cache, rank=1, workers=2)
    assert len(calls) == 2
    (tmp_path / 'val.wav').write_bytes(b'changed audio')
    prepare_sync_metadata(datasets, {}, cache, workers=2)
    assert calls.count('val') == 2 and calls.count('train') == 1
    # A different task uses only part of the shared dataset, with new settings.
    # Updating its entry must preserve records belonging to other tasks.
    prepare_sync_metadata([datasets[0]], {'sample_rate': 8000}, cache, workers=2)
    payload = json.loads(cache.read_text())
    assert payload['version'] == 2
    assert set(payload['pairs']) == {'train', 'val'}
    assert payload['pairs']['train']['settings']['sample_rate'] == 8000
    assert payload['pairs']['val']['settings']['sample_rate'] == 16000
    prepare_sync_metadata([datasets[1]], {}, cache, workers=2)
    assert calls.count('val') == 2
    # Adding an unseen pair extends the file, retaining both existing pairs.
    extra = dict(pair_id='extra', video_path=rows[0]['video_path'], audio_path=rows[0]['audio_path'])
    prepare_sync_metadata([SimpleNamespace(rows=[extra])], {}, cache, workers=2)
    assert calls.count('extra') == 1
    assert set(json.loads(cache.read_text())['pairs']) == {'train', 'val', 'extra'}


@pytest.mark.parametrize('rank', [0, 1])
def test_va_sync_preflight_missing_media_fails_on_every_rank(tmp_path, rank):
    from types import SimpleNamespace

    row = dict(pair_id='missing', video_path=str(tmp_path / 'missing.mp4'),
               audio_path=str(tmp_path / 'missing.wav'))
    with pytest.raises(RuntimeError, match='pair_id=missing.*missing.mp4'):
        prepare_sync_metadata([SimpleNamespace(rows=[row])], {}, tmp_path / 'cache.json', rank=rank)


def test_va_sync_preflight_reuses_legacy_shared_file(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import datasets.va_lejepa.sync_preflight as preflight

    video, audio = tmp_path / 'x.mp4', tmp_path / 'x.wav'
    video.write_bytes(b'video')
    audio.write_bytes(b'audio')
    row = dict(pair_id='x', video_path=str(video), audio_path=str(audio))
    entry = dict(signature=preflight._signature(row), video={'duration': 6.}, audio={'duration': 6.},
                 diagnostics={'av_offset_seconds': 0.})
    cache = tmp_path / 'legacy.json'
    cache.write_text(json.dumps(dict(version=1, sample_rate=16000, sync={}, minimum_seconds=.1,
                                    pairs={'x': entry, 'another_task': entry})))
    monkeypatch.setattr(preflight, '_check_pair', lambda *args: pytest.fail('legacy cache must be reused'))
    prepare_sync_metadata([SimpleNamespace(rows=[row])], {}, cache)
    assert row['_va_sync_metadata']['video']['duration'] == 6.
    assert set(json.loads(cache.read_text())['pairs']) == {'x', 'another_task'}
    assert not preflight._matches(row['_va_sync_metadata'], dict(row, av_offset_seconds=.01),
                                  preflight._signature(row), preflight._settings(16000, {}, .1))


def test_va_sync_preflight_file_override_and_mental_default(tmp_path, monkeypatch):
    from datasets.va_lejepa.sync_preflight import sync_preflight_path

    monkeypatch.chdir(tmp_path)
    assert sync_preflight_path({'sync_preflight_file': 'OUTPUT/finetune_va/mental/va_sync_preflight.json'},
                               'OUTPUT/finetune_va/mental/RESULT-total/instance-sentences8') == (
        tmp_path / 'OUTPUT/finetune_va/mental/va_sync_preflight.json')
    assert sync_preflight_path({'sync_preflight_file': str(tmp_path / 'custom.json')},
                              'OUTPUT/finetune_va/mental/RESULT-total') == tmp_path / 'custom.json'
    assert sync_preflight_path({}, 'OUTPUT/finetune_va/classification/task') == (
        tmp_path / 'OUTPUT/finetune_va/classification/task/va_sync_preflight.json')


@pytest.mark.parametrize('cfg', [{}, {'sync_preflight_file': None}, {'sync_preflight_file': ''},
                                 {'sync_preflight_file': '   '}])
def test_va_sync_preflight_empty_path_uses_task_output(tmp_path, monkeypatch, cfg):
    from datasets.va_lejepa.sync_preflight import sync_preflight_path

    monkeypatch.chdir(tmp_path)
    assert sync_preflight_path(cfg, 'OUTPUT/finetune_va/mental/RESULT-total/instance-sentences8') == (
        tmp_path / 'OUTPUT/finetune_va/mental/RESULT-total/instance-sentences8/va_sync_preflight.json')


def test_va_decoder_uses_preflight_metadata_without_reprobing(monkeypatch):
    import sys
    from types import SimpleNamespace
    import datasets.va_lejepa.av_decoder as decoder_module

    class Reader:
        def __init__(self, *args, **kwargs):
            pass
        def get_avg_fps(self):
            return 8
        def __len__(self):
            return 48

    monkeypatch.setitem(sys.modules, 'decord', SimpleNamespace(VideoReader=Reader, cpu=lambda _: None))
    monkeypatch.setattr(decoder_module, 'load_audio', lambda *args: torch.zeros(96000))
    monkeypatch.setattr(decoder_module, 'probe_media', lambda *args: pytest.fail('unexpected ffprobe'))
    monkeypatch.setattr(decoder_module, 'validate_sync', lambda *args: pytest.fail('unexpected sync check'))
    row = dict(video_path='video.mp4', audio_path='audio.wav',
               _va_sync_metadata=dict(video={'duration': 6.}, audio={'duration': 6.},
                   diagnostics={'duration_tolerance_seconds': .5, 'audio_shift_seconds': 0.}))
    decoder = decoder_module.AVDecoder(row, 16000, {})
    assert decoder.video_duration == 6.


def test_sampler_and_real_fps():
    random.seed(3)
    global_,local=AVTimeSampler()(10.,10.)
    assert global_[1]-global_[0]==pytest.approx(6.)
    assert all(global_[0]<=start<end<=global_[1] for start,end in local)
    indices,times=frame_indices(*global_,48,29.97,300)
    assert torch.equal(times,indices.double()/29.97)
    assert indices.unique().numel()==48
    with pytest.raises(ValueError,match='shorter'):
        AVTimeSampler(short_policy='error')(4.,4.)


def test_two_steps_checkpoint_resume_branch_expansion(tmp_path):
    model=tiny_va(('feature','late'))
    cfg=dict(lr_video_pretrained=1e-4,lr_audio_pretrained=2e-4,lr_new=1e-3,total_steps=3,warmup_steps=1,weight_decay=.01)
    optimizer=_optimizer(model,cfg)
    ema=ModelEMA(model,update_every=1)
    criterion=VABranchLoss(model,{'sigreg':{'num_proj':4,'knots':3}})
    for step in range(2):
        optimizer.zero_grad()
        loss=criterion(model(batch_data()))['loss']
        loss.backward()
        _schedule(optimizer,step,cfg)
        optimizer.step()
        ema.update(model,step+1)
    ratios={g['group_name']:g['lr']/g['base_lr'] for g in optimizer.param_groups}
    assert len(set(ratios.values()))==1
    path=tmp_path/'latest.pt'
    save_checkpoint(path,model,optimizer,ema=ema,step=2,epoch=1,config=cfg)
    clone=tiny_va(('feature','late'))
    checkpoint=load_checkpoint(path,clone,_optimizer(clone,cfg),ema=ModelEMA(clone))
    load_checkpoint(path,clone,scaler=torch.amp.GradScaler('cuda',enabled=False))
    assert checkpoint['step']==2 and 'global_step' not in checkpoint
    assert all(torch.equal(v,clone.state_dict()[k]) for k,v in model.state_dict().items())
    expanded=tiny_va(('early','feature','late'))
    load_checkpoint(path,expanded,allow_new_branches=True)
    ddp=dict(checkpoint,model={'module.'+k:v.clone() for k,v in checkpoint['model'].items()})
    torch.save(ddp,tmp_path/'ddp.pt')
    load_checkpoint(tmp_path/'ddp.pt',clone)


def test_dataset_pair_owner_and_decode_failure(tmp_path):
    manifest=tmp_path/'pairs.csv'
    manifest.write_text('pair_id,source_id,video_path,audio_path\nx,x,/a/x.mp4,/b/x.wav\ny,y,/a/y.mp4,/b/y.wav\n')
    class Decoder:
        def __init__(self,row,sample_rate,sync):
            self.video_duration=self.audio_duration=8.
            self.diagnostics={'duration_delta':0.,'start_delta':0.,'repeated':False,'padded':False}
        def decode(self,interval,frames):
            start,end=interval
            return dict(video=torch.zeros(frames,16,16,3,dtype=torch.uint8),audio=torch.ones(round((end-start)*100)),
                audio_lengths=torch.tensor(round((end-start)*100)),start_time=torch.tensor(start),end_time=torch.tensor(end),
                video_frame_times=start+torch.arange(frames)*(end-start)/frames,video_frame_indices=torch.arange(frames),
                audio_sample_range=torch.tensor([round(start*100),round(end*100)]))
    cfg=dict(manifests=[str(manifest)],sample_rate=100,global_seconds=6.,local_seconds=2.,local_views=4,
        video_frames_global=48,video_frames_local=16,video_fps=8,video_global_size=16,video_local_size=8)
    dataset=VALeJEPADataset(cfg,decoder_factory=Decoder)
    sample=dataset[0]
    assert sample['pair_id']=='x'
    batch=collate_va_lejepa([sample,dataset[1]])
    assert batch['global']['video'].shape==(2,3,48,16,16)
    assert batch['global']['audio'].shape==(2,600)
    assert batch['local']['audio'].shape==(2,4,200)
    class Failed(Decoder):
        def decode(self,*args): raise ValueError('audio broken')
    dataset.decoder_factory=Failed
    with pytest.raises(RuntimeError,match='pair_id=x'):
        dataset[0]


@pytest.mark.parametrize('profile_steps', [0, 2])
@pytest.mark.parametrize('save_intermediate', [False, True])
def test_pretrain_entry_accumulation_and_full_resume(tmp_path,monkeypatch,caplog,profile_steps,save_intermediate):
    caplog.set_level('INFO', logger='app.pretrain_va_lejepa.train')
    import app.pretrain_va_lejepa.train as train
    from torch.utils.data import DataLoader, Dataset
    class Samples(Dataset):
        epoch=0
        def __len__(self): return 3
        def __getitem__(self,index):
            sample=view(1)
            local=view(1,2,1.)
            return {'global':{k:v[0] for k,v in sample.items()},'local':[{k:v[0] for k,v in local.items()}],
                'pair_id':str(index),'source_id':str(index),'video_path':'v','audio_path':'a',
                'sync_diagnostics':{'duration_delta':0.,'start_delta':0.,'repeated':False,'padded':False}}
    class Sampler:
        def set_epoch(self,epoch): pass
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(train,'build_va_lejepa',lambda *args,**kwargs:tiny_va(('feature','late')))
    monkeypatch.setattr(train,'make_va_lejepa_loader',lambda *args:(None,DataLoader(Samples(),batch_size=1,collate_fn=collate_va_lejepa),Sampler()))
    cfg=dict(folder=str(tmp_path),model={},data={},optimization=dict(total_steps=2,warmup_steps=1,grad_accum_steps=2,
        lr_video_pretrained=1e-4,lr_audio_pretrained=2e-4,lr_new=1e-3),meta=dict(auto_resume=True,log_every_steps=1,save_every_steps=1,
            profile_steps=profile_steps,profile_save_checkpoint=True,save_intermediate_checkpoints=save_intermediate),
        ema=dict(enabled=True,update_every=1),loss={'sigreg':{'num_proj':4,'knots':3}})
    train.main(cfg)
    # Emulate history written before the timing column was introduced.
    history = tmp_path/'logs/history.csv'
    with history.open() as handle:
        previous = list(csv.DictReader(handle))
    fields = [key for key in previous[0] if key != 'step_seconds']
    with history.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(previous)
    cfg['optimization']['total_steps']=3
    train.main(cfg)
    state=torch.load(tmp_path/'latest.pt',weights_only=False)
    assert state['step']==3 and state['optimizer'] and state['ema']
    assert len(state['rng_states'])==1
    for step in (1, 2, 3):
        path = tmp_path / f'step-{step}.pt'
        assert path.exists() == save_intermediate
        if save_intermediate:
            saved = torch.load(path, weights_only=False)
            assert saved['step'] == step and saved['optimizer'] and saved['ema']
            assert len(saved['rng_states']) == 1
            assert saved['batch_offset'] > 0
    rows=list(csv.DictReader((tmp_path/'logs/history.csv').open()))
    assert [int(r['step']) for r in rows]==[1,2,3]
    assert rows[0]['step_seconds'] == '' and float(rows[-1]['step_seconds']) > 0
    messages = [r.getMessage() for r in caplog.records if r.getMessage().startswith('step=')]
    expected_fields = ['step', 'loss', 'inv', 'sigreg', 'std', 'rank', 'lr', 'wd', 'grad', 'clips/s']
    assert [message.split()[0] for message in messages] == ['step=1/2', 'step=2/2', 'step=3/3']
    for message in messages:
        assert [field.split('=')[0] for field in message.split()] == expected_fields
        assert all(float(field.split('=')[1]) >= 0 for field in message.split()[1:])

    timing_path = tmp_path / 'logs/step_timing_rank0.csv'
    if profile_steps:
        with timing_path.open() as handle:
            timings = list(csv.DictReader(handle))
        assert [int(r['step']) for r in timings] == [1, 2, 3]
        for row in timings:
            assert int(row['micro_batches']) == 2
            assert int(row['samples']) == 2
            assert int(row['encoder_calls']) == 4
            assert float(row['backward_seconds']) > 0
            assert float(row['checkpoint_seconds']) > 0
            assert float(row['forward_seconds']) >= sum(float(row[k + '_seconds'])
                for k in ('video_encoder', 'audio_encoder', 'alignment', 'fusion', 'projector'))
        # A diagnostic run stops after additional steps without replacing the
        # checkpoint, even when it crosses a configured save interval.
        cfg['optimization']['total_steps'] = 100
        cfg['meta'].update(profile_steps=1, profile_save_checkpoint=False)
        result = train.main(cfg)
        assert result['step'] == 4 and result['latest_checkpoint'] is None
        assert torch.load(tmp_path/'latest.pt', weights_only=False)['step'] == 3
        with timing_path.open() as handle:
            assert float(list(csv.DictReader(handle))[-1]['checkpoint_seconds']) == 0
    else:
        assert not timing_path.exists()


def test_branch_sigreg_remains_float32_under_autocast():
    model=tiny_va()
    with torch.autocast('cpu',dtype=torch.bfloat16):
        output=model(batch_data())
        losses=VABranchLoss(model,{'sigreg':{'knots':3,'num_proj':4}})(output)
    assert losses['branches']['feature']['sigreg_loss'].dtype==torch.float32
    assert losses['loss'].dtype==torch.float32


def test_equal_backbone_dimensions_still_use_independent_adapters():
    cfg=tiny_audio()
    cfg['encoder'].update(d_model=24,nhead=3,dim_feedforward=48)
    video=tiny_va().video_encoder
    model=VALeJEPA(video,AudioLeEncoder(cfg),dict(enabled=['feature'],common_dim=12,projection_dim=6,
        projector_hidden_dim=16,input_adapter={'hidden_dim':16},feature={'depth':1,'nhead':3}),100)
    adapters=model.input_adapters['feature']
    assert adapters.video[0].weight is not adapters.audio[0].weight
    loss=VABranchLoss(model,{'sigreg':{'num_proj':4,'knots':3}})(model(batch_data()))['loss']
    loss.backward()
    assert adapters.video[0].weight.grad.norm()>0 and adapters.audio[0].weight.grad.norm()>0


def test_actual_default_audio_cnn_geometry_and_branch_loss_weights():
    from app.main import load_config
    from models.audio_jepa.extractor import ConvFeatureExtractor
    cfg=load_config('CONFIGS/models/pretrain/audio-video/lejepa/vitl-emotion2vec.yaml')['model']['audio']['extractor']
    extractor=ConvFeatureExtractor(cfg['conv_layers'])
    assert cnn_geometry(extractor)==(320,400,199.5)
    assert extractor.output_length(6*16000)==299
    model=tiny_va(('feature','late'))
    model.loss_weights={'feature':.25,'late':2.}
    losses=VABranchLoss(model,{'sigreg':{'num_proj':4,'knots':3}})(model(batch_data()))
    assert torch.allclose(losses['loss'],.25*losses['branches']['feature']['loss']+2*losses['branches']['late']['loss'])


@pytest.mark.parametrize('seconds', [.1, 1., 4., 6., 8.])
def test_short_sampler_preserves_real_interval(seconds):
    global_, locals_ = AVTimeSampler(training=False)(seconds, seconds)
    assert global_[1] - global_[0] == pytest.approx(min(seconds, 6.))
    assert all(global_[0] <= a < b <= global_[1] for a, b in locals_)
    assert all(b - a == pytest.approx(min(seconds, 2.)) for a, b in locals_)
    with pytest.raises(ValueError, match='minimum_seconds'):
        AVTimeSampler()(0., 0.)


def test_short_dataset_zero_padding_after_normalization(tmp_path):
    manifest = tmp_path / 'short.csv'
    manifest.write_text('pair_id,source_id,video_path,audio_path\nx,x,/a/x.mp4,/b/x.wav\n')
    class Decoder:
        def __init__(self, *args):
            self.video_duration = self.audio_duration = 1.5
            self.diagnostics = {'padded': False, 'repeated': False}
        def decode(self, interval, frames):
            start, end = interval
            length = round((end - start) * 100)
            return dict(video=torch.ones(frames,16,16,3,dtype=torch.uint8), audio=torch.arange(length).float(),
                audio_lengths=torch.tensor(length), start_time=torch.tensor(start), end_time=torch.tensor(end),
                video_frame_times=start+torch.arange(frames)*(end-start)/frames,
                video_frame_indices=torch.arange(frames), audio_sample_range=torch.tensor([0,length]))
    cfg = dict(manifests=[str(manifest)],sample_rate=100,video_global_size=16,video_local_size=8)
    dataset = VALeJEPADataset(cfg, training=False, decoder_factory=Decoder)
    sample = dataset[0]
    for item, frames, samples in [(sample['global'],48,600), *[(v,16,200) for v in sample['local']]]:
        assert item['video'].shape == (3,frames,16,16)
        assert item['audio'].shape == (samples,)
        assert item['video_lengths'] == 12 and item['audio_lengths'] == 150
        assert item['end_time'] - item['start_time'] == 1.5
        assert torch.count_nonzero(item['video'][:,12:]) == 0
        assert torch.count_nonzero(item['audio'][150:]) == 0
        assert item['video_padding_mask'].sum() == frames - 12
        assert item['audio_padding_mask'].sum() == samples - 150
    assert sample['sync_diagnostics']['padded'] and not sample['sync_diagnostics']['repeated']
    batch = collate_va_lejepa([sample, sample])
    assert batch['local']['video_lengths'].shape == (2,4)
    dataset = VALeJEPADataset(dict(cfg,short_policy='error'), decoder_factory=Decoder)
    with pytest.raises(RuntimeError,match='shorter'):
        dataset[0]


def test_padded_mixed_lengths_encode_and_backward_ignore_padding():
    import torch.nn.functional as F
    model = tiny_va(('early','feature','late')).eval()
    long = view(1)
    short = view(1,2,1.)
    expected = model.encode_view(short)
    padded = dict(short)
    padded['video'] = F.pad(short['video'], (0,0,0,0,0,2))
    padded['audio'] = F.pad(short['audio'], (0,100))
    for key in ('video_frame_times','video_frame_indices'):
        padded[key] = F.pad(short[key], (0,2))
    mixed = {key: torch.cat([long[key], padded[key]], 0) for key in long}
    mixed['video_lengths'] = torch.tensor([4,2])
    output = model.encode_view(mixed)
    for mode in model.enabled_modes:
        assert torch.allclose(output[mode][1:], expected[mode], atol=1e-5)
    mixed['video'][1,:,2:] = 1e6
    mixed['audio'][1,100:] = 1e6
    after, grouped = model.encode_view(mixed, return_alignment=True)
    assert isinstance(grouped, list) and len(grouped) == 2
    for mode in model.enabled_modes:
        assert torch.allclose(output[mode], after[mode], atol=1e-5)
    sum(result.sum() for result in after.values()).backward()
    assert model.video_encoder.patch_embed.proj.weight.grad is not None
    assert model.audio_encoder.backbone.feature_extractor.conv_blocks[0].conv.weight.grad is not None


def test_fixed_size_va_batch_encodes_once_without_length_groups():
    import torch.nn.functional as F
    model = tiny_va(('feature',))
    model.group_by_lengths = False
    long = view(1)
    short = view(1, 2, 1.)
    short['video'] = F.pad(short['video'], (0, 0, 0, 0, 0, 2))
    short['audio'] = F.pad(short['audio'], (0, 100))
    short['video_frame_times'] = torch.tensor([[0., .5, .75, .875]], dtype=torch.float64)
    short['video_frame_indices'] = F.pad(short['video_frame_indices'], (0, 2))
    mixed = {key: torch.cat([long[key], short[key]], 0) for key in long}
    mixed['video_lengths'] = torch.tensor([4, 2])
    mixed['video_padding_mask'] = torch.tensor([[False] * 4, [False, False, True, True]])
    calls = []
    model.video_encoder.register_forward_hook(lambda *_: calls.append(1))
    output = model.encode_view(mixed)['feature']
    assert output.shape == (2, model.common_dim)
    assert torch.isfinite(output).all()
    assert len(calls) == 1
    output.sum().backward()
    assert model.video_encoder.patch_embed.proj.weight.grad is not None



@pytest.mark.parametrize('audio_seconds,source_fps', [(1.5,16), (1.53,16), (1.3,16), (1.5,4), (1.5,40)])
def test_real_short_media_decode_zero_padding(tmp_path, audio_seconds, source_fps):
    import shutil
    import subprocess
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        pytest.skip('ffmpeg/ffprobe unavailable')
    pytest.importorskip('decord')
    video = tmp_path / 'short.mp4'
    audio = tmp_path / 'short.wav'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i',f'color=c=red:s=32x32:r={source_fps}:d=1.5',
                    '-an','-c:v','mpeg4',str(video)], check=True)
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i',f'sine=frequency=440:sample_rate=16000:duration={audio_seconds}',
                    str(audio)], check=True)
    manifest = tmp_path / 'pairs.csv'
    manifest.write_text(f'pair_id,source_id,video_path,audio_path\nshort,short,{video},{audio}\n')
    dataset = VALeJEPADataset(dict(manifests=[str(manifest)],local_views=0,video_global_size=16,
                                  short_video_full_frames=True),training=False)
    sample = dataset[0]
    view_ = sample['global']
    common_seconds = min(1.5, audio_seconds)
    frames = min(48, int(common_seconds * source_fps))
    samples = round(common_seconds * 16000)
    assert view_['video_lengths'] == frames and view_['audio_lengths'] == samples
    assert view_['audio'].shape == (96000,)
    assert torch.count_nonzero(view_['audio'][samples:]) == 0
    assert torch.count_nonzero(view_['video'][:,frames:]) == 0
    assert view_['end_time'] == pytest.approx(common_seconds)
    assert (torch.diff(view_['video_frame_times']) > 0).all()
    assert view_['video_frame_times'][-1] < view_['end_time']
    assert sample['sync_diagnostics']['padded']


@pytest.mark.parametrize('video_seconds,audio_seconds,start', [(6., 6.03, 0.), (6., 5.7, .05), (6., 6.4, -.05)])
def test_sync_accepts_small_timing_differences(video_seconds, audio_seconds, start):
    diagnostics = validate_sync(
        {'duration': video_seconds, 'start': 0., 'fps': 25.},
        {'duration': audio_seconds, 'start': start, 'sample_rate': 16000},
        {'pair_id': 'small'}, {})
    assert diagnostics['audio_shift_seconds'] == start


def test_sync_frame_tolerance_and_explicit_strict_limits():
    video = {'duration': 6., 'start': 0., 'fps': 25.}
    audio = {'duration': 6.06, 'start': 0., 'sample_rate': 16000}
    validate_sync(video, audio, {'pair_id': 'frames'}, {'duration_tolerance_seconds': .02})
    with pytest.raises(ValueError, match='mismatch'):
        validate_sync(video, audio, {'pair_id': 'strict'},
                      {'duration_tolerance_seconds': .02, 'duration_tolerance_frames': 0})


@pytest.mark.parametrize('shift', [.05, -.05])
def test_decoder_crops_common_timeline_and_audio_tokens(tmp_path, monkeypatch, shift):
    import sys
    import types
    import numpy as np
    import datasets.va_lejepa.av_decoder as decoding
    from models.va_lejepa.encoders import audio_token_output
    class Reader:
        def __init__(self, *args, **kwargs): pass
        def get_avg_fps(self): return 25.
        def __len__(self): return 50
        def get_batch(self, indices):
            return types.SimpleNamespace(asnumpy=lambda: np.zeros((len(indices),16,16,3), dtype=np.uint8))
    monkeypatch.setitem(sys.modules, 'decord', types.SimpleNamespace(VideoReader=Reader,cpu=lambda n:n))
    monkeypatch.setattr(decoding, 'probe_media', lambda path, kind:
        dict(duration=2., start=0. if kind=='video' else shift, fps=25., sample_rate=100))
    monkeypatch.setattr(decoding, 'load_audio', lambda *args: torch.arange(200).float())
    decoder = decoding.AVDecoder({'video_path':'v','audio_path':'a','pair_id':'x'},100,{})
    assert decoder.video_duration == pytest.approx(1.95)
    decoded = decoder.decode((0.,1.),8)
    assert decoded['audio_sample_range'][0] == (0 if shift>0 else 5)
    assert decoded['audio'][0] == (0 if shift>0 else 5)
    assert (decoded['video_frame_times'] >= 0).all()
    output = audio_token_output(AudioLeEncoder(tiny_audio()).eval(),
                               {key: value[None] for key,value in decoded.items()},100)
    _, _, center = cnn_geometry(AudioLeEncoder(tiny_audio()).backbone.feature_extractor)
    assert output.token_times[0,0] == pytest.approx(center/100)


def test_decoder_audio_crop_rounding_never_exceeds_window():
    import types
    import numpy as np
    import datasets.va_lejepa.av_decoder as decoding

    class Reader:
        def __len__(self): return 250
        def get_batch(self, indices):
            return types.SimpleNamespace(asnumpy=lambda: np.zeros((len(indices), 16, 16, 3), dtype=np.uint8))

    decoder = object.__new__(decoding.AVDecoder)
    decoder.reader = Reader()
    decoder.fps = 30.
    decoder.audio_origin = decoder.video_origin = 0.
    decoder.sample_rate = 16000
    decoder.waveform = torch.zeros(132000)
    interval = (1.1249687499999999, 7.12496875)
    decoded = decoder.decode(interval, 48)
    assert decoded['audio_lengths'] == 96000
    assert decoded['audio_sample_range'].tolist() == [17999, 113999]


@pytest.mark.parametrize('local_views', [0, 4])
@pytest.mark.parametrize('mixed_lengths', [False, True])
def test_batched_locals_preserve_outputs_loss_and_gradients(local_views, mixed_lengths):
    sequential = tiny_va(('early', 'feature', 'late'))
    batched = copy.deepcopy(sequential)
    batched.batch_local_views = True
    data = batch_data(locals_=max(local_views, 1))
    if not local_views:
        data['local'] = {'video': torch.empty(2, 0)}
    if mixed_lengths:
        data['global']['video_lengths'] = torch.tensor([4, 2])
        data['global']['audio_lengths'][1] = 100
        data['global']['end_time'][1] = data['global']['start_time'][1] + 1.
        if local_views:
            data['local']['video_lengths'] = torch.tensor([[2]*local_views, [1]*local_views])
            data['local']['audio_lengths'][1] = 50
            data['local']['end_time'][1] = data['local']['start_time'][1] + .5
    counts = {'sequential': 0, 'batched': 0}
    def count(name):
        def hook(*args): counts[name] += 1
        return hook
    sequential.video_encoder.register_forward_hook(count('sequential'))
    batched.video_encoder.register_forward_hook(count('batched'))
    reference = sequential(data)
    actual = batched(data)
    for mode in reference:
        for view_name in ('global', 'local'):
            torch.testing.assert_close(actual[mode][view_name], reference[mode][view_name], rtol=2e-5, atol=2e-6)
    loss_cfg = {'sigreg': {'knots': 5, 'num_proj': 8}}
    torch.manual_seed(19)
    reference_loss = VABranchLoss(sequential, loss_cfg)(reference)['loss']
    torch.manual_seed(19)
    actual_loss = VABranchLoss(batched, loss_cfg)(actual)['loss']
    torch.testing.assert_close(actual_loss, reference_loss, rtol=2e-5, atol=2e-6)
    reference_loss.backward()
    actual_loss.backward()
    for (name, expected), (_, parameter) in zip(sequential.named_parameters(), batched.named_parameters()):
        if expected.grad is None:
            assert parameter.grad is None, name
        else:
            torch.testing.assert_close(parameter.grad, expected.grad, rtol=5e-4, atol=2e-6, msg=name)
    if local_views:
        assert counts['batched'] < counts['sequential']


@pytest.mark.parametrize('checkpoint_family', ['audio', 'video', 'fusion', 'all'])
def test_checkpoint_execution_choices_preserve_loss_and_gradients(checkpoint_family):
    reference = tiny_va()
    reference.video_encoder.use_activation_checkpointing = True
    actual = copy.deepcopy(reference)
    if checkpoint_family in ('audio', 'all'):
        actual.audio_checkpointing = False
    if checkpoint_family in ('video', 'all'):
        actual.video_encoder.use_activation_checkpointing = False
    if checkpoint_family in ('fusion', 'all'):
        actual.fusion_adapters['feature'].checkpointing = False
    data = batch_data()
    loss_cfg = {'sigreg': {'knots': 5, 'num_proj': 8}}
    torch.manual_seed(19)
    expected_loss = VABranchLoss(reference, loss_cfg)(reference(data))['loss']
    torch.manual_seed(19)
    actual_loss = VABranchLoss(actual, loss_cfg)(actual(data))['loss']
    torch.testing.assert_close(actual_loss, expected_loss)
    expected_loss.backward()
    actual_loss.backward()
    for (name, expected), (_, parameter) in zip(reference.named_parameters(), actual.named_parameters()):
        if expected.grad is None:
            assert parameter.grad is None, name
        else:
            torch.testing.assert_close(parameter.grad, expected.grad, msg=name)


def test_v2_ema_accumulates_small_updates_and_resumes_in_fp32(tmp_path):
    student = tiny_va().bfloat16()
    name, weight = next(iter(student.named_parameters()))
    with torch.no_grad():
        weight.fill_(1.0)
    ema = GPUTeacherEMA(student)
    ema.load_state_dict({'shadow': student.state_dict()})
    with torch.no_grad():
        weight.fill_(2.0)
    for _ in range(8):
        ema.update(student, step=10_000, total_steps=10_000)

    path = tmp_path / 'ema.pt'
    save_checkpoint(path, student, ema=ema, step=10_000)
    resumed = GPUTeacherEMA(student)
    state = load_checkpoint(path, student, ema=resumed)
    saved = state['ema']['shadow'][name]
    expected = torch.full_like(saved, 2.0 - 0.9995**8, dtype=torch.float32)
    torch.testing.assert_close(saved, expected, rtol=0.0, atol=2e-7)
    torch.testing.assert_close(resumed.teacher.state_dict()[name], saved, rtol=0, atol=0)
    ema.update(student, step=10_000, total_steps=10_000)
    resumed.update(student, step=10_000, total_steps=10_000)
    torch.testing.assert_close(resumed.teacher.state_dict()[name], ema.teacher.state_dict()[name], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA EMA comparison')
def test_cuda_ema_matches_cpu_and_checkpoint_reuses_shadow(tmp_path):
    cpu = tiny_va()
    gpu = copy.deepcopy(cpu).cuda()
    cpu_ema = ModelEMA(cpu, decay=.99, update_every=32, device='cpu')
    gpu_ema = ModelEMA(gpu, decay=.99, update_every=32, device='cuda:0')
    for step in (1, 31, 32, 33, 64):
        with torch.no_grad():
            for parameter in cpu.parameters():
                parameter.add_(.001)
        gpu.load_state_dict(cpu.state_dict())
        assert cpu_ema.update(cpu, step) == gpu_ema.update(gpu, step)
    assert gpu_ema.num_updates == cpu_ema.num_updates == 2
    for name, expected in cpu_ema.shadow.items():
        torch.testing.assert_close(gpu_ema.shadow[name].cpu(), expected, rtol=1e-6, atol=1e-7)
    path = tmp_path / 'gpu_ema.pt'
    save_checkpoint(path, gpu, ema=gpu_ema, step=64)
    state = torch.load(path, weights_only=False)
    for name, value in state['ema']['shadow'].items():
        assert value.device.type == 'cpu'
        assert value.data_ptr() == state['state_dict_ema'][name].data_ptr()
    restored = ModelEMA(gpu, device='cuda:0')
    load_checkpoint(path, gpu, ema=restored)
    assert restored.last_step == 64 and restored.num_updates == 2
    for name, value in restored.shadow.items():
        torch.testing.assert_close(value, gpu_ema.shadow[name], rtol=0, atol=0)


def test_fusion_averages_probabilities_and_scalar_regression():
    import numpy as np
    from utils.late_fusion import combine
    a, v = np.array([[.9, .1]]), np.array([[.2, .8]])
    assert np.allclose(np.exp(combine(a, v, .25, 'classification')), .25*a+.75*v)
    assert np.allclose(combine(np.array([1.]), np.array([3.]), .5, 'regression'), [[2.]])


def test_pair_filter_rejects_too_short_pairs(tmp_path):
    import numpy as np
    import soundfile
    import datasets.va_lejepa.pair_filter as pair_filter
    pytest.importorskip('decord')
    import subprocess, shutil
    if shutil.which('ffmpeg') is None:
        pytest.skip('ffmpeg unavailable')
    def make(name, seconds):
        video, audio = tmp_path / f'{name}.mp4', tmp_path / f'{name}.wav'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=c=gray:s=32x32:r=30',
                        '-t', str(seconds), '-pix_fmt', 'yuv420p', str(video)], check=True)
        soundfile.write(audio, np.zeros(int(16000 * seconds), dtype='float32'), 16000)
        return dict(pair_id=name, audio_path=str(audio), video_path=str(video))
    assert pair_filter.paired_media_readable(make('long', 1.0))
    assert not pair_filter.paired_media_readable(make('short', 0.04))
    assert pair_filter.paired_media_readable(make('short2', 0.04), minimum_seconds=0.01)
