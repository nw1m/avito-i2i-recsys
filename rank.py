import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

FEATURES = [
    'candidate_score','anchor_coview','anchor_contact','recent_coview',
    'recent_contact','user_views','user_favorites','seen','hours_since_seen',
    'hours_since_first_seen','item_views','item_favorites','item_contacts',
    'item_views_1d','item_contacts_7d','hours_since_item_event',
    'same_location','preferred_location','user_location_views','contact_rate',
    'recent_contact_rate','user_group_views','user_group_contacts','anchor_age','group',
    'user_views_1d','user_views_6h','user_favorites_1d','hours_since_view','hours_since_favorite',
    'item_contacts_1d','item_views_6h','item_favorites_7d','contact_rate_1d','anchor_to_recent_coview','favorite_rate'
]
DTYPE = np.dtype([('item','<i4'),('label','<i4'),('x','<f4',(len(FEATURES),))])
DISCOUNT = 1 / np.log2(np.arange(2, 12))

def load_part(prefix):
    m = np.fromfile(str(prefix)+'.meta', dtype='<i4').reshape(-1,3)
    path = str(prefix)+'.bin'
    rows = np.memmap(path, dtype=DTYPE, mode='r')
    assert m[:,1].sum() == len(rows)
    return rows, m

def metrics(rows, meta, pred):
    off=0
    ndcg=[]
    recall=[]
    for _, n, target in meta:
        if not target:
            off += n
            continue
        labels = rows['label'][off:off+n]
        order = np.argsort(-pred[off:off+n], kind='stable')[:10]
        ndcg.append((labels[order]*DISCOUNT[:len(order)]).sum()/DISCOUNT[:min(target,10)].sum())
        recall.append(labels.sum()/target)
        off+=n
    return {'NDCG@10':float(np.mean(ndcg)), 'Recall@100':float(np.mean(recall)), 'queries':len(ndcg)}

def train(work, output):
    parts=[load_part(work/s) for s in ('train4','train3','train')]
    va,vm=load_part(work/'valid')
    total=sum(len(r) for r,_ in parts)
    X=np.empty((total,len(FEATURES)),dtype=np.float32)
    y=np.empty(total,dtype=np.int32)
    groups=[]
    off=0
    for rows,meta in parts:
        X[off:off+len(rows)]=rows['x']
        y[off:off+len(rows)]=rows['label']
        groups.append(meta[:,1].copy())
        off+=len(rows)
    groups=np.concatenate(groups)
    train_set=lgb.Dataset(X,label=y,group=groups,feature_name=FEATURES)
    valid_x=np.ascontiguousarray(va['x'])
    valid_set=lgb.Dataset(valid_x,label=va['label'],group=vm[:,1],reference=train_set)
    # В знаменателе учитываются и релевантные объявления, не попавшие в кандидаты.
    offsets=np.r_[0,np.cumsum(vm[:,1])[:-1]]
    full=vm[:,1]==100
    idx=offsets[full,None]+np.arange(100)
    labels=va['label'][idx]
    denom=np.array([DISCOUNT[:min(t,10)].sum() for t in vm[:,2]])
    def exact_score(preds, dataset):
        scores=preds[idx]
        order=np.argsort(-scores,axis=1,kind='stable')[:,:10]
        dcg=(np.take_along_axis(labels,order,axis=1)*DISCOUNT).sum(axis=1)
        result=(dcg/denom[full]).sum()
        for start,n,d in zip(offsets[~full],vm[~full,1],denom[~full]):
            rank=np.argsort(-preds[start:start+n],kind='stable')[:10]
            result+=(va['label'][start+rank]*DISCOUNT[:len(rank)]).sum()/d
        return 'exact_ndcg10',float(result/len(vm)),True
    params=dict(objective='lambdarank',metric='None',lambdarank_truncation_level=15,
                learning_rate=.075,num_leaves=31,min_data_in_leaf=200,
                feature_fraction=.9,max_bin=63,verbosity=-1,seed=42,
                deterministic=True,force_col_wise=True,num_threads=6)
    model=lgb.train(params,train_set,valid_sets=[valid_set],feval=exact_score,
                   num_boost_round=110,callbacks=[lgb.early_stopping(15),lgb.log_evaluation(10)])
    model.save_model(str(output/'ranker.txt'))
    pred=model.predict(valid_x,num_threads=6)
    report={'baseline':metrics(va,vm,va['x'][:,0]),'ranker':metrics(va,vm,pred),
            'iterations':model.best_iteration,'train_queries':len(groups),'features':len(FEATURES)}
    (output/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(report,flush=True)


def predict(work, output, data):
    model=lgb.Booster(model_file=str(output/'ranker.txt'))
    ids=pd.read_csv(work/'request_ids.csv')['request_id'].tolist()
    result=['']*len(ids)
    for k in range(6):
        rows, meta=load_part(work/f'test.{k}')
        offset=0
        # Обрабатываем батчами, чтобы не держать все признаки в памяти.
        for start in range(0,len(meta),3000):
            batch=meta[start:start+3000]
            count=int(batch[:,1].sum())
            part=rows[offset:offset+count]
            scores=model.predict(np.ascontiguousarray(part['x']),num_threads=6)
            off=0
            for qi,n,_ in batch:
                order=np.argsort(-scores[off:off+n],kind='stable')[:10]
                result[qi]=' '.join(map(str,part['item'][off:off+n][order]))
                off+=n
            offset+=count
        print('predicted part',k,flush=True)
    with (output/'answer_extra.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n'); writer.writerow(['request_id','item_ids'])
        writer.writerows(zip(ids,result))
    pred=dict(zip(ids,result))
    requests=pd.read_parquet(data/'requests.parquet',columns=['request_id'])
    with (output/'answer.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n'); writer.writerow(['request_id','item_ids'])
        writer.writerows((r,pred[r]) for r in requests.request_id)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['train','predict'])
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--output',type=Path,default=Path('solution'))
    p.add_argument('--data',type=Path,required=True)
    a=p.parse_args()
    if a.mode=='train':train(a.work,a.output)
    else:predict(a.work,a.output,a.data)
