"""Join local copies of completed results by scenario. No training imports."""
from pathlib import Path
import argparse, csv, statistics, json


def rows(folder,part):
    path=folder/part/'weeks.csv'
    with path.open(encoding='utf-8-sig') as stream:
        data={}
        for row in csv.DictReader(stream):
            rec=data.setdefault(row['scenario'],{})
            if row['method'] in rec:
                raise ValueError(f'Duplicate: {path} {row["scenario"]}')
            rec[row['method']]=float(row['U'])
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--part',required=True,choices=['dev','mc','real'])
    p.add_argument('--job',type=Path,required=True)
    p.add_argument('--open',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    by=rows(args.job,args.part)
    if args.open:
        other=rows(args.open,args.part)
        if args.part!='dev':
            for key in ('model_code','inputs','scripts','breakdown_p'):
                def metadata(path):return json.loads((path/'run.json').read_text(encoding='utf8'))
                if metadata(args.open)[key]!=metadata(args.job)[key]:
                    raise ValueError('Run mismatch: '+key)
        if set(by)!=set(other):raise ValueError('Mismatched week IDs')
        for sid in by:
            if 'A' in by[sid] and by[sid]['A']!=other[sid]['A']:
                raise ValueError('Conflicting A values')
            by[sid]['A']=other[sid]['A']
    if args.part!='dev' and len(by)!={'mc':200,'real':2}[args.part]:
        raise ValueError('Incomplete test')
    if not by or len({tuple(sorted(x)) for x in by.values()})!=1:
        raise ValueError('Incomplete paired results')
    table=[]
    for sid,score in sorted(by.items()):
        record=dict(scenario=sid,**score)
        for a,b in ('BA','FA','EA','FB','EB','EF'):
            if a in score and b in score:
                record[a+'_minus_'+b]=score[a]-score[b]
        table.append(record)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for k in list(table[0])[1:]:
        v=[r[k] for r in table]
        print(k,'n=',len(v),'mean=',statistics.mean(v),'sd=',statistics.stdev(v) if len(v)>1 else 'NA')

if __name__=='__main__': main()
