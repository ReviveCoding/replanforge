from pathlib import Path
import pandas as pd
from trial_core import ROOT
from analyze_trial import GROUPS
from verify_trial import csv_out

def main():
    out=ROOT/"analysis";op=pd.read_csv(out/"opportunities.csv")
    rows=[]
    for group,loads in GROUPS.items():
        data=op[op.load.isin(loads)]
        for arm,other in [("learned","static"),("learned","rank_only"),("learned_w1","learned"),
                          ("learned_w4","learned"),("learned_both","learned"),("learned_both","static")]:
            matched=data[data.arm==arm].merge(data[data.arm==other],on=["load","seed","call"],suffixes=("_a","_b"),
                                                validate="one_to_one")
            m=matched
            m["change"]="changed_existing"
            m.loc[m.tag_a.eq(m.tag_b),"change"]="unchanged"
            m.loc[m.tag_a.eq("hold")&m.tag_b.ne("hold"),"change"]="new_hold"
            m.loc[m.tag_b.eq("hold")&m.tag_a.ne("hold"),"change"]="new_action"
            m.loc[m.tag_a.eq("additional")&m.tag_b.ne("additional"),"change"]="new_w1_candidate"
            for typ,g in m.groupby("change"):
                delta={k:sum(g[k+"_a"]-g[k+"_b"]) for k in ("total","w1","focal","peer","w4")}
                rows.append(dict(group=group,arm=arm,comparator=other,change=typ,calls=len(g),
                                all_calls=len(m),**{k+"_per_all_opportunities":v/len(m) for k,v in delta.items()},
                                **{k+"_per_changed_call":v/len(g) for k,v in delta.items()}))
    csv_out(out/"decision_changes.csv",rows)
if __name__=="__main__":main()
