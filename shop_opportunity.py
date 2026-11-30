"""Descriptive diagnostics on the unchanged, released shop trajectories."""
from collections import Counter
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from unittest.mock import patch
from src.evidence_io import fresh_destinations, publish_outputs

ROOT = Path(__file__).resolve().parent
FORWARD = ROOT / 'records' / 'forward'
sys.path.insert(0, str(FORWARD))
import shop
from base import make, read_gz, digest

class ObservedShop(shop.Shop):
    def __init__(self, sc, level):
        super().__init__(sc, level)
        self.by_period = {'h42': Counter(), 'after': Counter()}
        self.windows = []

    def advance(self, t):
        start = self.now
        assigned = sum(a.active is not None for a in self.machines)
        down_work = tuple(i for i,a in enumerate(self.machines) if a.active is not None and a.down)
        queued = [(m,a) for m,a in enumerate(self.machines) if not a.down and a.active is None and a.queue]
        full = assigned == self.worker_limit
        assert self.limited and self.material_on
        weight4 = sum(self.jobs[j].weight==4 for j in self.held)
        per = Counter()
        per['backlog_job_s'] = len(self.held)
        per['backlog_high_job_s'] = weight4
        per['down_assigned_worker_s'] = len(down_work)
        for m, machine in queued:
            head = machine.queue[0]
            ready = self.material[(head%self.n)%3] > 0
            if full:
                per['labor_wait_s'] += 1
                if ready:
                    if down_work:
                        per['transfer_overlap_s'] += 1
                        key = (m, head, down_work)
                        if t-start > 1e-12:
                            if self.windows and self.windows[-1][2] == key and abs(self.windows[-1][1]-start) < 1e-9:
                                self.windows[-1][1] = t
                            else: self.windows.append([start,t,key])
                    else: per['both_productive_s'] += 1
                else: per['labor_and_material_s'] += 1
            if not ready:
                per['material_wait_s'] += 1
                if not full and any(self.material[(j%self.n)%3] > 0 for j in machine.queue[1:]):
                    per['material_bypass_spare_s'] += 1
        for part,dt in [('h42', max(0, min(42,t)-start)),('after', max(0,t-max(42,start)))]:
            if dt:
                for key, value in per.items():
                    self.by_period[part][key] += value*dt
        super().advance(t)

    def log(self, kind, **fields):
        super().log(kind, **fields)
        if kind != 'start': return
        p = self.by_period['h42' if self.now<=42+1e-8 else 'after']
        p['starts'] += 1
        machine, job = fields['machine'], fields['job']
        # A start is logged immediately after assigning the operator and consuming its material.
        if sum(a.active is not None for a in self.machines) != self.worker_limit: return
        stock=self.material[:]
        stock[fields['material']] += 1
        alternatives=[(i,self.jobs[a.queue[0]]) for i,a in enumerate(self.machines)
                      if i!=machine and not a.down and a.active is None and a.queue and stock[(a.queue[0]%self.n)%3]>0]
        if not alternatives:return
        choices=[other for _,other in alternatives]
        picked=self.jobs[job]
        p['last_worker_contested'] += 1
        if any(abs(other.release-picked.release)<1e-8 for other in choices):
            p['release_tie'] += 1
        if picked.weight<4 and any(other.weight==4 for other in choices):
            p['low_before_urgent'] += 1
            urgent=[(i,other) for i,other in alternatives if other.weight==4]
            if any(abs(other.release-picked.release)<1e-8 for i,other in urgent):
                p['low_before_urgent_tied_release'] += 1
            if any(other.due<picked.due-1e-8 for i,other in urgent):
                p['low_before_urgent_earlier_due'] += 1
            if any(other.due<picked.due-1e-8 and other.times[i]<=picked.times[machine]+1e-8 for i,other in urgent):
                p['low_before_urgent_earlier_due_no_longer'] += 1
        if picked.due>min(other.due for other in choices)+1e-8:
            p['fifo_not_earliest_due'] += 1

def main(output_dir):
    fresh_destinations([output_dir])
    freq=json.loads((FORWARD/'design/frequency.json').read_text())['act']
    datasets=[]
    for path in sorted((FORWARD/'results/shop').glob('*_resources.json.gz')):
        block=read_gz(path)
        for arm in ('static','capacity'):
            source=block['arms'][arm]; sc=make(block['load'],block['seed']); assert digest(sc.export())==block['scene']
            plant=ObservedShop(sc,'resources')
            with patch.object(shop,'Shop',return_value=plant):
                rec=shop.episode(sc,arm,'resources',freq,replay=source['calls'])
            for k in ('calendar_sha256','clear_sha256','customer_completions','shop_at42','shop_at_clear','events'):
                assert rec[k]==source[k],(path,arm,k)
            a,b=plant.by_period.values()
            full=a+b
            for tt,fr in [(a,'shop_at42'),(full,'shop_at_clear')]:
                for key,src in [('labor_wait_s','labor_wait_machine_seconds'),('material_wait_s','material_wait_machine_seconds'),('backlog_job_s','external_buffer_job_seconds')]:
                    assert abs(tt[key]-source[fr].get(src,0))<1e-6
                assert abs(tt['labor_wait_s']-tt['transfer_overlap_s']-tt['both_productive_s']-tt['labor_and_material_s'])<1e-7
            assert abs(sum(e-s for s,e,_ in plant.windows)-full['transfer_overlap_s'])<1e-7
            datasets.append(dict(load=block['load'],seed=block['seed'],arm=arm,at42=dict(a),clear=dict(full),
                                 windows=[round(e-s,9) for s,e,_ in plant.windows], loss=source['summary']['clear_loss'],
                                 relief=source['summary']['relief_applied']))
    for arm in ('static','capacity'):
        cases=[d for d in datasets if d['arm']==arm]
        for phase in ['at42','clear']:
            for group in ['all','moderate','transition','heavy']:
                pts=[d for d in cases if group=='all' or d['load']==group]
                total=Counter()
                for p in pts:total.update(p[phase])
                keys=['transfer_overlap_s','labor_wait_s','both_productive_s','labor_and_material_s','material_wait_s','material_bypass_spare_s','backlog_job_s','backlog_high_job_s','down_assigned_worker_s','last_worker_contested','low_before_urgent','fifo_not_earliest_due','starts']
                counts=[round(total[k]/len(pts),3) for k in keys]
                anychance=sum(p[phase].get('transfer_overlap_s',0)>1e-8 for p in pts)
                print(arm,phase,group, len(pts),*counts,'opportunity tapes',anychance)
        data=[x for i in cases for x in i['windows']]
        print(arm,'n windows',len(data),'median',np.median(data),'tapes',sum(len(i['windows'])>0 for i in cases),
                'frac time windows>=1s',sum(t for t in data if t>=1)/sum(data),'any low before urgent',sum(d['clear'].get('low_before_urgent',0)>0 for d in cases),'relief sum',sum(d['relief'] for d in cases))
    publish_outputs({'descriptive.json': json.dumps(datasets).encode()}, [output_dir])

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    main(parser.parse_args().output_dir)

