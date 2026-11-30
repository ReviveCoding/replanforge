"""Korean report tables, derived directly from the adjudicated CSV files."""
import pandas as pd
from trial_core import ROOT,ARMS

OUT=ROOT/"analysis"
NAMES={"simple":"기존 단순 교환","insert":"삽입 단독","static":"기존 삽입·교환 선택",
       "static_w1":"기존 선택 + 가중치 1 보호","static_w4":"기존 선택 + 가중치 4 보호","static_both":"기존 선택 + 두 보호",
       "learned":"학습 선택·보류","learned_w1":"학습 + 가중치 1 보호","learned_w4":"학습 + 가중치 4 보호",
       "learned_both":"학습 + 두 보호","random":"무작위 선택·보류","rank_only":"학습 순위만 적용"}
GROUP={"moderate":"보통 부하","transition":"부하 전환","heavy":"고부하","urgent":"긴급 주문 집중","repair":"고장·복귀 집중","standard":"표준 세 조건","old_mix":"보통·고부하"}
def fmt(x,d=2,sign=False):
    if abs(x)<.5*10**(-d):x=0.
    return (f"{x:+.{d}f}" if sign else f"{x:.{d}f}").replace("-","−")
def table(columns,rows):
    return "\n".join(["| "+" | ".join(columns)+" |","|"+"|".join("---" for _ in columns)+"|"]+["| "+" | ".join(map(str,r))+" |" for r in rows])
def ci(r,family=False,d=2):
    a,b=("family_lo","family_hi") if family else ("lo","hi")
    return f"{fmt(r.delta,d,True)} [{fmt(r[a],d,True)}, {fmt(r[b],d,True)}]"
def render():
    means=pd.read_csv(OUT/"arm_means.csv").set_index(["clock","group","arm"])
    effects=pd.read_csv(OUT/"paired_contrasts.csv").set_index(["clock","group","arm","comparator","metric"])
    prs=pd.read_csv(OUT/"primary.csv")
    exact=pd.read_csv(OUT/"exact_mix.csv")
    candidate=pd.read_csv(OUT/"candidate_prediction.csv")
    stage=pd.read_csv(OUT/"one_change_policy.csv").set_index(["group","arm"])
    check=pd.read_csv(OUT/"scenario_checks.csv")
    latency=pd.read_csv(OUT/"inference_latency.csv").set_index(["group","arm"])
    att=pd.read_csv(OUT/"job_attribution_summary.csv").set_index(["group","subset"])
    out={}
    def e(a,b,k,g="standard",c="common"):return effects.loc[c,g,a,b,k]
    row=[]
    for _,r in prs.iterrows():
        m={"operation_loss":"42초 총손실, 점","w1_s_per_job":"가중치 1 완료 지각, 초/작업","severe24_pct":"가중치 4 큰 손실 발생률, %p"}[r.metric]
        d=3 if r.metric=="w1_s_per_job" else 2
        row.append([NAMES[r.arm]+" 대 "+NAMES[r.comparator],m,fmt(r.comparator_mean,d)+" → "+fmt(r.arm_mean,d),
                    ci(r,True,d),"감소 확인" if r.family_hi<0 else "증가 확인" if r.family_lo>0 else "방향 미확정"])
    out["primary"]=table(["비교","지표","비교군 → 시험군","평균 차이 [98.75% 구간]","판정"],row)
    row=[]
    for a in ARMS:
        v=means.loc["common","standard",a]
        row.append([NAMES[a],fmt(v.operation_loss),fmt(v.lower_loss),fmt(v.w1_s_per_job,3),
                    fmt(v.loss_w4),fmt(v.severe24_pct),fmt(v.tail95_w4),fmt(v.relief_applied,3)])
    out["arms"]=table(["정책","전체 손실","가중치 1·2 손실","가중치 1 지각, 초/작업","가중치 4 손실",
                       "큰 손실, %","최악 5% 평균, 점","실행 건/회차"],row)
    row=[]
    for g in list(GROUP)[:5]:
        x=check[check.load==g]
        v=means.loc["common",g,"learned"]
        a=e("learned","static","operation_loss",g)
        b=e("learned_both","learned","w1_s_per_job",g)
        h=e("learned_both","learned","severe24_pct",g)
        t=e("learned_both","learned","tail95_w4",g)
        row.append([GROUP[g],len(x),int(x.opportunities.sum()),ci(a),fmt(b.delta,3,True),fmt(h.delta,2,True),fmt(t.delta,2,True)])
    out["strata"]=table(["조건","시나리오","공통 선택 기회","학습 대 기존 총손실 차이 [95% 구간]",
                         "두 보호 추가 시 가중치 1 지각, 초","큰 손실 차이, %p","최악 5% 차이, 점"],row)
    row=[]
    for aa,bb in [("learned","static"),("learned","insert"),("learned","random"),("learned","rank_only"),
                  ("learned_w1","learned"),("learned_w4","learned"),("learned_both","learned"),("learned_both","static")]:
        row.append([NAMES[aa]+" 대 "+NAMES[bb],ci(e(aa,bb,"operation_loss",c="measured")),
                   ci(e(aa,bb,"w1_s_per_job",c="measured"),d=3),ci(e(aa,bb,"severe24_pct",c="measured")),
                   ci(e(aa,bb,"end_to_end_ms",c="measured"))])
    out["measured"]=table(["정책 비교","42초 전체 손실, 점","완료 지각, 가중치 1 초/작업","큰 손실 발생률, %p",
                           "계산·검증 시간, ms/회차"],row)
    row=[]
    for a,b in [("learned","rank_only"),("learned","random"),("learned_w1","learned"),
                ("learned_w4","learned"),("learned_both","learned"),("learned_both","static")]:
        row.append([NAMES[a]+" 대 "+NAMES[b],ci(e(a,b,"operation_loss")),ci(e(a,b,"clear_loss")),
                    ci(e(a,b,"severe24_pct")),ci(e(a,b,"tail95_w4"))])
    out["ablate"]=table(["비교","42초 전체 손실, 점","최종 완료까지 전체 손실, 점","큰 손실 발생률, %p",
                         "최악 5% 평균 손실, 점"],row)
    out["mix"]=table(["정책","기회","보류","기존 삽입","기존 교환","가중치 1 추가 후보",
                    "선택한 정책, 점","같은 횟수 무작위 기댓값, 점","차이, 점","양측 무작위화 p"],
        [[NAMES[r.arm],int(r.opportunities),int(r.hold),int(r.representative_insert),int(r.representative_exchange),int(r.additional),
          fmt(r.observed),fmt(r.exact_random_expected),fmt(r.difference,2,True),fmt(r.two_sided_randomization_p,3)]
         for _,r in exact[exact.group=="standard"].iterrows()])
    ext=pd.read_csv(OUT/"guard_random_comparison.csv")
    ext=ext[(ext.group=="standard")&(ext.arm=="learned_both")&(ext.comparator=="guard_random")].set_index("metric")
    fields=[("operation_loss","42초 총손실, 점",2),("loss_w1","가중치 1 마감 손실, 점",2),
            ("w1_s_per_job","가중치 1 완료 지각, 초/작업",3),("severe24_pct","큰 손실 발생률, %",2),
            ("tail95_relative","기준 대비 악화가 가장 큰 5% 평균, 점",2),
            ("tail95_absolute","가중치 4 손실 자체가 가장 큰 5% 평균, 점",2)]
    out["guard_control"]=table(["지표","두 보호 적용","보류 빈도를 맞춘 무작위 정책","차이 [탐색적 95% 구간]"],
          [[lab,fmt(ext.loc[k].arm_mean,de),fmt(ext.loc[k].comparator_mean,de),ci(ext.loc[k],d=de)] for k,lab,de in fields])
    row=[]
    for a in ["static","rank_only","learned","learned_w1","learned_w4","learned_both"]:
        r=stage.loc["standard",a]
        row.append([NAMES[a],int(r.hold),int(r.applied),int(r.additional),fmt(r.total,2,True),
                    fmt(r.focal,2,True),fmt(r.peer,2,True),fmt(r.w1,2,True),fmt(r.w4,2,True)])
    out["single"]=table(["방식","보류","실제 재배치","추가 후보 선택","전체 손실 차이","뒤로 밀린 가중치 1",
                         "다른 가중치 1","가중치 1 전체","가중치 4 전체"],row)
    row=[]
    for g in ["standard","urgent","repair"]:
        r=candidate[(candidate.group==g)&(candidate.candidate_set=="all")].iloc[0]
        x=att.loc[g,"w4_severe"] if (g,"w4_severe") in att.index else None
        row.append([GROUP[g],int(r.n),int(r.severe),fmt(r.auc_base,3)+" → "+fmt(r.auc_probes,3),
                    fmt(r.brier_base,3)+" → "+fmt(r.brier_probes,3),fmt(r.mean_probability,3)+" / "+fmt(r.prevalence,3),
                    (" / ".join(fmt(x[k],1,True) for k in ["future4","known_transfer4","known_other4"]) if x is not None else "해당 없음")])
    out["risk"]=table(["조건","후보","큰 손실 후보","AUC 기존 → 상황 변수 추가","Brier 기존 → 추가",
                       "예측 확률 / 발생률","큰 손실 후보의 가중치 4 기여, 새 도착 / 기존 고장 재배치 / 기타 기존"],row)
    row=[]
    for a in ["static","learned","learned_w1","learned_w4","learned_both"]:
        r=latency.loc["standard",a];v=means.loc["measured","standard",a]
        row.append([NAMES[a],fmt(v.end_to_end_ms,2),fmt(r.wall_p95_ms,2),int(r.proposals),
                    fmt(r.selector_proposed_p95_ms,3) if pd.notna(r.selector_proposed_p95_ms) else "해당 없음"])
    out["time"]=table(["정책","회차당 계산·검증, ms","호출 계산시간 95백분위, ms","재배치 제안 수","제안 호출의 추가 선택시간 95백분위, ms"],row)
    return out
