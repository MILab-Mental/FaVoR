import pytest
import torch
from test_va_lejepa import tiny_va, batch_data
from models.va_lejepa.finetune import VAFinetuner
from app.finetune_va.train import _loss, _epoch_summary, task_metrics, EvaluationSampler


@pytest.mark.parametrize('rank', [0, 1])
def test_file_logging_appends_without_duplicates_and_switches_output(tmp_path, monkeypatch, rank):
    import logging
    import app.finetune_va.train as train

    logger = logging.Logger('va-file-test')
    monkeypatch.setattr(train, 'LOGGER', logger)
    filename = 'train.log' if rank == 0 else 'train-rank1.log'
    try:
        train._configure_file_logging(tmp_path, rank)
        logger.info('first run')
        train._configure_file_logging(tmp_path, rank)
        logger.info('resumed run')
        text = (tmp_path / filename).read_text()
        assert text.count('first run') == text.count('resumed run') == 1
        assert logger.propagate == (rank == 0)
        other = tmp_path / 'other'
        other.mkdir()
        train._configure_file_logging(other, rank)
        logger.info('other experiment')
        assert 'other experiment' not in (tmp_path / filename).read_text()
        assert 'other experiment' in (other / filename).read_text()
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()


@pytest.mark.parametrize('task,expected', [
    ('classification', 'epoch=2 train_loss=0.1000 val_loss=0.2000 train_acc=0.9000 val_acc=0.8000 train_f1=0.7000 val_f1=0.6000 best=0.5000'),
    ('multi_label_classification', 'epoch=2 train_loss=0.1000 val_loss=0.2000 train_subset_acc=0.9000 val_subset_acc=0.8000 train_f1=0.7000 val_f1=0.6000 val_hamming=0.3000 best=0.5000'),
    ('regression', 'epoch=2 train_loss=0.1000 val_loss=0.2000 train_mae=0.4000 val_mae=0.5000 train_rmse=0.6000 val_rmse=0.7000 best=0.5000'),
])
def test_epoch_summary_matches_single_modality(task, expected):
    row = dict(train_loss=.1, val_loss=.2, train_accuracy=.9, val_accuracy=.8,
               train_f1_macro=.7, val_f1_macro=.6, val_hamming_loss=.3,
               train_mae=.4, val_mae=.5, train_rmse=.6, val_rmse=.7)
    assert _epoch_summary(2, task, row, .5) == expected


@pytest.mark.parametrize('path,resume,rank,initialize,loads', [
    (None, None, 0, True, []),
    (None, None, 1, False, []),
    ('va_pretrain.pt', None, 0, False, ['va_pretrain.pt']),
    (None, 'finetune_latest.pt', 0, False, []),
])
def test_initialization_selects_separate_backbones_or_va_checkpoint(monkeypatch, path, resume, rank, initialize, loads):
    import app.finetune_va.train as train

    calls, loaded = [], []
    model = object()
    def build(*args, **kwargs):
        calls.append(kwargs['initialize'])
        return model
    monkeypatch.setattr(train, 'build_va_lejepa', build)
    monkeypatch.setattr(train, 'load_checkpoint', lambda source, *args, **kwargs: loaded.append(source))
    assert train._initialize_va({}, {}, {'pretrained_checkpoint': path}, resume, rank) is model
    assert calls == [initialize]
    assert loaded == loads


@pytest.mark.parametrize('strategy',['separate_logits','transformer'])
@pytest.mark.parametrize('task',['classification','regression','multi_label_classification'])
def test_task_heads_forward_backward(task,strategy):
    model=VAFinetuner(tiny_va(('feature','late')),1 if task=='regression' else 3,
                      {'branch_aggregation':strategy,'aggregator_nhead':3,'aggregator_depth':1})
    output=model(batch_data())
    if task=='classification':
        labels=torch.tensor([0,2]); criterion=torch.nn.CrossEntropyLoss()
    elif task=='regression':
        labels=torch.tensor([.1,.9]); criterion=torch.nn.MSELoss()
    else:
        labels=torch.tensor([[1.,0.,1.],[0.,1.,0.]]); criterion=torch.nn.BCEWithLogitsLoss()
    loss=_loss(output,labels,criterion,task,.1)
    loss.backward()
    assert model.heads['feature'].weight.grad is not None
    metrics,_,_,_=task_metrics(labels.tolist(),output['logits'].detach().tolist(),task,3)
    assert 'mae' in metrics if task=='regression' else 'f1_macro' in metrics


@pytest.mark.parametrize('freeze_encoders,freeze_fusion',[(True,True),(True,False),(False,False)])
def test_probe_fusion_only_end_to_end(freeze_encoders,freeze_fusion):
    model=VAFinetuner(tiny_va(),3,{'freeze_video_encoder':freeze_encoders,'freeze_audio_encoder':freeze_encoders,
                                 'freeze_fusion_adapter':freeze_fusion})
    model.train()
    assert model.va.video_encoder.training != freeze_encoders
    loss=model(batch_data())['logits'].square().mean()
    loss.backward()
    assert (model.va.video_encoder.patch_embed.proj.weight.grad is None)==freeze_encoders
    assert (model.va.input_adapters['feature'].video[0].weight.grad is None)==freeze_fusion
    assert all(not p.requires_grad for p in model.va.loss_projectors.parameters())


def test_eval_sampler_no_duplicate_padding():
    indices=[list(EvaluationSampler(list(range(5)),rank,2)) for rank in range(2)]
    assert sorted(indices[0]+indices[1])==list(range(5))


def test_instance_head_accepts_single_clip_batches():
    model = VAFinetuner(tiny_va(), 3,
                        {'instance_aggregator': {'pooling': 'attention', 'hidden_dim': 8}})
    output = model(batch_data())
    assert output['logits'].shape == (2, 3)
    output['logits'].square().mean().backward()
    assert model.heads['feature'][-1].weight.grad is not None


@pytest.mark.parametrize('task',['classification','regression','multi_label_classification'])
def test_finetune_entry_best_latest_predictions_resume(tmp_path,monkeypatch,task):
    import app.finetune_va.train as train
    from test_va_lejepa import view
    from torch.utils.data import Dataset
    from models.va_lejepa import save_checkpoint
    class Samples(Dataset):
        epoch=0
        def __init__(self,*args):
            self.labels=[0,1] if task=='classification' else [.1,.9] if task=='regression' else [[1.,0.],[0.,1.]]
        def __len__(self): return 2
        def __getitem__(self,index):
            sample=view(1)
            return {'global':{k:v[0] for k,v in sample.items()},'local':[],
                'label':torch.as_tensor(self.labels[index],dtype=torch.long if task=='classification' else torch.float32),
                'pair_id':str(index),'source_id':str(index),'video_path':'v','audio_path':'a','sync_diagnostics':{}}
    pretrained=tmp_path/'pretrain.pt'
    save_checkpoint(pretrained,tiny_va())
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(train,'build_va_lejepa',lambda *args,**kwargs:tiny_va())
    monkeypatch.setattr(train,'AVCSVDataset',Samples)
    monkeypatch.setattr(train,'filter_paired_datasets',lambda *args,**kwargs:None)
    monkeypatch.setattr(train,'prepare_sync_metadata',lambda *args,**kwargs:0)
    cfg=dict(folder=str(tmp_path/'ft'),model={},data=dict(task=task,num_class=2,num_workers=0,batch_size=2),
        optimization=dict(epochs=1,lr=.001),finetune=dict(pretrained_checkpoint=str(pretrained)),meta=dict(auto_resume=True,save_latest=True))
    train.main(cfg)
    if task == 'classification':
        # A stop between saving best.pt and publishing latest.pt leaves a resumable epoch.
        (tmp_path/'ft/latest.pt').unlink()
    cfg['optimization']['epochs']=2
    train.main(cfg)
    state=torch.load(tmp_path/'ft/latest.pt',weights_only=False)
    assert state['epoch']==2 and state['step']==2
    assert (tmp_path/'ft/best.pt').exists() and (tmp_path/'ft/logs/predictions.csv').exists()
    text = (tmp_path / 'ft/train.log').read_text()
    assert text.count('epoch=1 ') == text.count('epoch=2 ') == 1
    assert 'VA finetune rank=0/1' in text
    assert all('val_loss' in row and ('train_mae' if task=='regression' else 'train_f1_macro') in row
               for row in state['history'])
    logs = tmp_path/'ft/logs'
    assert all((logs/name).exists() for name in
               ('history.csv', 'metrics_curves.png', 'best.csv',
                'train_best_predict.csv', 'eval_best_predict.csv'))
    if task == 'classification':
        assert (logs/'confusion_matrix_best.png').exists()
    elif task == 'multi_label_classification':
        assert (logs/'per_class_f1_best.png').exists()
