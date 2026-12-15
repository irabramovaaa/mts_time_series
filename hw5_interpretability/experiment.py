"""Обучение, проверка компонент и оценка моделей ДЗ5."""
import itertools
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
import matplotlib.pyplot as plt

sys.path.append('../hw4_probabilistic')
import demand as dm
from model import training_windows
from models import make_model


def setup():
    cfg = yaml.safe_load(Path('config.yaml').read_text(encoding='utf-8'))
    old = yaml.safe_load(Path(cfg['hw4_config']).read_text(encoding='utf-8'))
    sales = dm.clean_sales(dm.load_online_retail(Path('../hw4_probabilistic')/old['data']['path']))
    panel = dm.build_panel(sales)
    work = pd.DatetimeIndex(sales.Date.unique())
    end = pd.Timestamp(old['split']['val_start'])-pd.Timedelta(days=1)
    d = old['data']
    info = dm.product_groups(panel, work, end, d['min_train_sale_days'], d['sparse_share'], d['regular_share'])
    history = panel.loc[:end, info.index]
    denom = (history-history.shift(7)).abs().mean()
    val = dm.forecast_origins(old['split']['val_start'], pd.Timestamp(old['split']['test_start'])-pd.Timedelta(days=1),14,14)
    test = dm.forecast_origins(old['split']['test_start'], panel.index.max(),14,14)
    return cfg, old, panel, info, denom, val, test, dm.closed_weekdays(work,end)


def inputs(values, ends, series, context):
    x = values[ends[:,None]+np.arange(-context+1,1),series[:,None]]
    scale = np.maximum(np.nanmean(x,axis=1),1.)
    return torch.tensor(np.nan_to_num(x/scale[:,None]),dtype=torch.float32), scale


def predict(net, panel, info, origins, params, closed, recent=56):
    parts=[]
    net.eval()
    for origin in origins:
        codes=dm.eligible_products(panel,info,origin,recent)
        values=panel[codes].values
        x,scale=inputs(values,np.full(len(codes),panel.index.get_loc(origin)-1),np.arange(len(codes)),params['context'])
        with torch.no_grad():
            a,b=net.components(x)
            raw=net(x).numpy().astype(float)*scale[:,None]
            a=a.numpy().astype(float)*scale[:,None]
            b=b.numpy().astype(float)*scale[:,None]
        dates=origin+pd.to_timedelta(np.arange(14),unit='D')
        pred=np.maximum(raw,0)
        pred[:,dates.day_of_week.isin(closed)]=0
        # Вклад обработки нужен, чтобы сумма объясняла именно финальный прогноз.
        correction=pred-raw
        assert np.allclose(a+b,raw,atol=1e-3,rtol=1e-5)
        assert np.allclose(a+b+correction,pred,atol=1e-3,rtol=1e-5)
        f=pd.DataFrame({'StockCode':np.repeat(codes,14),'date':np.tile(dates,len(codes)),
            'origin':origin,'step':np.tile(np.arange(1,15),len(codes)),
            'component_1':a.ravel(),'component_2':b.ravel(),'raw':raw.ravel(),
            'correction':correction.ravel(),'prediction':pred.ravel()})
        parts.append(dm.add_actuals(f,panel))
    return pd.concat(parts,ignore_index=True)


def fit(name, params, panel, fit_end, cfg, score=None, epochs=None, seed=None):
    seed=cfg['seed'] if seed is None else seed
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=make_model(name,params)
    opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'])
    values=panel.values
    ends,series=training_windows(values,panel.index.get_loc(fit_end),params['context'],14)
    best=np.inf; state=None; bad=0; hist=[]
    for epoch in range(epochs or cfg['max_epochs']):
        net.train()
        take=rng.choice(len(ends),min(cfg['windows_per_epoch'],len(ends)),replace=False)
        for start in range(0,len(take),cfg['batch_size']):
            k=take[start:start+cfg['batch_size']]
            x,scale=inputs(values,ends[k],series[k],params['context'])
            y=torch.tensor(values[ends[k,None]+np.arange(1,15),series[k,None]],dtype=torch.float32)
            # Нормирую батч для устойчивости градиентов; числитель - MAE в штуках.
            scales=torch.tensor(scale,dtype=torch.float32)[:,None]
            loss=(net(x)*scales-y).abs().mean()/scales.mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if score is not None:
            value=score(net); hist.append(value)
            if value<best:
                best=value; state={k:v.clone() for k,v in net.state_dict().items()}; bad=0
            else:
                bad+=1
            if bad>=cfg['patience']: break
    if state is not None: net.load_state_dict(state)
    return net,hist


def baseline(panel,info,origins,old,closed):
    parts=[]
    for o in origins:
        products=dm.eligible_products(panel,info,o,old['data']['recent_days'])
        f=dm.seasonal_naive(panel,o,products,14,old['baseline']['season'],old['baseline']['history'])
        parts.append(f.assign(origin=o))
    f=dm.add_actuals(dm.zero_closed_days(pd.concat(parts,ignore_index=True),closed),panel)
    return f.rename(columns={'P50':'prediction'}).assign(model='seasonal naive')


def metrics(f,by,denom):
    f=f.copy()
    f['ae']=(f.actual-f.prediction).abs()
    scale=f.StockCode.map(denom)
    f['scaled']=f.ae/scale.where(scale>0)
    return f.groupby(by,observed=True).agg(MAE=('ae','mean'),MASE=('scaled','mean'),
        observations=('ae','size'),mase_observations=('scaled','count'))


def run(cfg,old,panel,info,denom,val,test,closed):
    Path('results').mkdir(exist_ok=True)
    train_end=val[0]-pd.Timedelta(days=1)
    fit_end=test[0]-pd.Timedelta(days=1)
    tuning=[]; selected={}; finals={}; stability=[]
    for name,grid in cfg['tuning'].items():
        candidates=[]
        for vals in itertools.product(*grid.values()):
            params={**dict(zip(grid,vals)),'horizon':14}
            if name=='N-BEATS': params.update(cfg['nbeats'])
            score=lambda net: (lambda f: float((f.actual-f.prediction).abs().mean()))(predict(net,panel,info,val,params,closed,old['data']['recent_days']))
            net,hist=fit(name,params,panel,train_end,cfg,score=score)
            row={'model':name,**params,'epochs':int(np.argmin(hist))+1,'validation_MAE':min(hist),'epochs_run':len(hist)}
            candidates.append((row,params))
            tuning.append(row)
            pd.DataFrame(tuning).to_csv('results/tuning.csv',index=False)
            print(name,params,'validation MAE',round(min(hist),4),'epochs',row['epochs'],flush=True)
        row,params=min(candidates,key=lambda item:item[0]['validation_MAE'])
        selected[name]={'params':params,'epochs':row['epochs'],'validation_MAE':row['validation_MAE']}
        net,_=fit(name,params,panel,fit_end,cfg,epochs=row['epochs'])
        f=predict(net,panel,info,test,params,closed,old['data']['recent_days']).assign(model=name)
        finals[name]=f
        torch.save(net.state_dict(),Path('results')/(name.lower()+'_weights.pt'))
        # Второй seed при фиксированных гиперпараметрах: чувствительность вкладов.
        other,_=fit(name,params,panel,fit_end,cfg,epochs=row['epochs'],seed=cfg['stability_seed'])
        alt=predict(other,panel,info,test,params,closed,old['data']['recent_days'])
        st=f[['StockCode','origin','step','date','prediction','component_1','component_2']].copy()
        for col in ['prediction','component_1','component_2']: st[col+'_seed1']=alt[col].values
        st['model']=name; stability.append(st)
    import json
    Path('results/selected.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
    forecasts=pd.concat([baseline(panel,info,test,old,closed),*finals.values()],ignore_index=True)
    forecasts['group']=forecasts.StockCode.map(info.group)
    # Сверка с точным набором товаро-дней и фактов предыдущей работы.
    old_fc=pd.read_csv('../hw4_probabilistic/results/test_forecasts.csv.gz',dtype={'StockCode':str},parse_dates=['origin','date'])
    keys=['origin','StockCode','step','date']
    reference=old_fc[old_fc.model=='seasonal naive'].sort_values(keys).reset_index(drop=True)
    for name,f in forecasts.groupby('model'):
        f=f.sort_values(keys).reset_index(drop=True)
        assert f[keys].equals(reference[keys]),name
        assert np.allclose(f.actual,reference.actual),name
        if name=='seasonal naive': assert np.allclose(f.prediction,reference.P50,atol=.0051)
    forecasts.to_csv('results/test_forecasts.csv.gz',index=False)
    pd.concat(stability,ignore_index=True).to_csv('results/stability.csv.gz',index=False)
    return forecasts,pd.DataFrame(tuning),selected,pd.concat(stability,ignore_index=True)


def choose_examples(panel,info,train_end,origins=None,recent=56):
    if origins is not None:
        available=set(info.index)
        for origin in origins:
            available &= set(dm.eligible_products(panel,info,origin,recent))
        info=info.loc[info.index.isin(available)]
    history=panel.loc[:train_end,info.index]
    examples={}
    for group in ['редкие','средние','регулярные']:
        sub=info[info.group==group].sort_values('mean_daily')
        examples[group]=sub.index[len(sub)//2]
    ratio=history.max()/history.mean().where(history.mean()>0)
    examples['всплески']=ratio.idxmax()
    change=(history.iloc[-28:].mean()-history.iloc[-56:-28].mean()).abs()/history.mean().clip(lower=1)
    examples['смена уровня']=change.idxmax()
    return examples


def plot_components(panel,fc,examples,origins):
    for origin in origins:
        fig,axes=plt.subplots(len(examples),2,figsize=(15,3*len(examples)),squeeze=False)
        for i,(label,code) in enumerate(examples.items()):
            hist=panel.loc[origin-pd.Timedelta(days=42):origin-pd.Timedelta(days=1),code]
            for j,name in enumerate(['DLinear','N-BEATS']):
                ax=axes[i,j]; f=fc[(fc.model==name)&(fc.StockCode==code)&(fc.origin==origin)]
                ax.plot(hist.index,hist.values,color='gray',label='история')
                ax.plot(f.date,f.actual,color='black',label='факт')
                ax.plot(f.date,f.prediction,lw=2,label='прогноз')
                ax.plot(f.date,f.component_1,'--',label='сглаженная' if name=='DLinear' else 'тренд')
                ax.plot(f.date,f.component_2,'--',label='остаточная' if name=='DLinear' else 'сезонная')
                ax.plot(f.date,f.correction,':',label='поправка обработки')
                ax.axvline(origin,color='gray',lw=.7); ax.axhline(0,color='gray',lw=.5)
                ax.set_title(f'{name}: {label}, {code}, {origin.date()}'); ax.grid(alpha=.2)
                ax.tick_params(axis='x',rotation=30)
                if i==0: ax.legend(fontsize=8,ncol=2)
        plt.tight_layout(); plt.show()
