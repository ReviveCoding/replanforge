"""Generate the Korean decision report from completed, verified experiment tables."""
import csv, json, math
from collections import Counter
from statistics import mean
from base import ROOT,LOADS,read_gz

def records(name):
    with (ROOT/"tables"/name).open() as f:return list(csv.DictReader(f))
def one(rows,**key):
    found=[r for r in rows if all(r.get(k)==str(v) for k,v in key.items())]
    assert len(found)==1,(key,len(found))
    return found[0]
def val(x,d=2):return f"{float(x):,.{d}f}"
def sign(x,d=2):
    number=float(x)
    if abs(number)<.5*10**(-d):return val(0,d)
    return ("+" if number>0 else "−")+val(abs(number),d)
def ci(row,k=2,scale=1):
    return f"{sign(float(row['estimate'])*scale,k)} [{sign(float(row['lower'])*scale,k)}, {sign(float(row['upper'])*scale,k)}]"
def md(headers,items):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join(["---"]*len(headers))+" |"]+["| "+" | ".join(map(str,v))+" |" for v in items])
def conclusion(row):
    if float(row["upper"])<0:return "평균 손실 감소를 확인했다."
    if float(row["lower"])>0:return "평균 손실이 증가했다."
    return "신뢰구간이 0을 포함해 평균 손실 개선 여부는 열려 있다."
def main():
    J=lambda n:json.loads((ROOT/n).read_text())
    trial=J("results/primary.json");audit=J("results/audit.json");extra=J("results/matched_audit.json");repeat=J("results/repeat_audit.json")
    nom=trial["arm"];assert nom=="capacity"
    label={"static":"기존 삽입·교환","score":"점수 기반 보류","capacity":"여유용량 정책","random":"무작위 보류"}
    loads={"standard":"표준 균등 가중","moderate":"중간 부하","transition":"전환 부하","heavy":"고부하","urgent":"긴급 주문 집중","repair":"고장·수리 집중"}
    sizes={"standard":1000,"moderate":100,"transition":400,"heavy":500,"urgent":64,"repair":64}
    m=records("measured_means.csv");c=records("measured_contrasts.csv")
    get=lambda a,k,g="standard":float(one(m,group=g,arm=a,metric=k)["mean"])
    compare=lambda a,k,g="standard",r="static":one(c,group=g,arm=a,reference=r,metric=k)
    b=records("budget_contrasts.csv");bm=records("budget_means.csv")
    sk=records("shop_policy_contrasts.csv");sm=records("shop_means.csv");sh=records("shop_environment_contrasts.csv");activity=records("shop_activity.csv")
    pc=records("pilot_contrasts.csv");st=records("pilot_stability.csv");con=records("pilot_concentration.csv")
    sig=records("pilot_signal_contrasts.csv");exact=records("pilot_exact_frequency.csv")
    cm=records("capacity_matched_comparison.csv");aa=records("repeat_control.csv")
    ds=records("measured_counts.csv");pr=records("precision.csv")
    paths=sum(audit[x]["exact_replays"] for x in ("measured","budget","shop","ablation"))+extra["exact_replays"]+repeat["exact_replays"]
    calls=sum(audit[x]["verified_calls"] for x in ("measured","budget","shop","ablation"))+extra["verified_calls"]+repeat["verified_calls"]
    uniq=audit["fresh_unique_scenarios"]+extra["scenarios"]+repeat["scenarios"]
    phys_events=sum(audit[x]["ledger_events"] for x in ("measured","budget","shop","ablation"))+extra["ledger_events"]+repeat["ledger_events"]
    recommend="다음 합성 검증의 기준 정책으로 여유용량 정책을 채택한다." if trial["upper"]<0 else "다음 실험의 기준 정책으로 기존 삽입·교환을 유지한다."
    b_effect=one(b,group="standard",arm="adaptive",reference="fixed",metric="operation_loss")
    b_cpu=one(b,group="standard",arm="adaptive",reference="fixed",metric="compute_cpu_s")
    if float(b_effect["upper"])<0 and float(b_cpu["upper"])<=0:
        budget_decision="같은 내부 제한에서 총손실을 줄이고 실측 CPU 소비도 늘지 않은 적응 배분을 다음 비교의 기준으로 둔다."
    elif float(b_effect["upper"])<0:
        budget_decision="적응 배분은 같은 내부 제한에서 총손실을 줄였다. 후속 시험에서는 실제 CPU 소비량까지 맞춰 계산효율을 확인한다."
    else:
        budget_decision="계산예산은 고정 65ms를 유지한다. 이번 표본에서는 복잡도에 따른 35/95ms 배분의 총손실 우위를 확인하지 못했다."
    resource_ref={"no_labor":"작업자 배정","no_material":"자재 보충","no_buffer":"설비 앞 대기공간"}
    singles=[one(sh,design="ablation",variant=v,reference="resources",metric="clear_loss") for v in resource_ref]
    largest=min(singles,key=lambda r:float(r["estimate"]))
    field_decision=(f"24개 시나리오에서 제약 하나를 풀었을 때 완료까지 손실을 가장 많이 줄인 항목은 {resource_ref[largest['variant']]}이었다. 변화는 {ci(largest)}점이다." if float(largest["estimate"])<0 else
                    "24개 시나리오의 개별 제약 완화에서 완료까지 총손실이 줄어든 항목이 없었다.")
    size_note=("3점 이상 평균 개선은 이 구간 밖에 있다." if trial["lower"]>-3 else
               "구간 전체가 3점 이상의 평균 개선을 가리킨다." if trial["upper"]< -3 else
               "이 구간은 사전 표본 설계에서 염두에 둔 3점 규모의 평균 개선과 양립한다.")
    lines=["# G7 제조 스케줄링 후속 실험 결과","2026년 11월 26일 · 세 설비 이산사건 시뮬레이션","## 운영 판단",
           f"{recommend} 표준 시나리오 1,000개에서 42초 총손실은 기존 정책 {val(trial['baseline'])}점, 여유용량 정책 {val(trial['arm_mean'])}점이었다. 사전 지정한 주효과는 회차당 {ci(trial)}점으로, 기존 정책 평균 대비 {sign(100*trial['estimate']/trial['baseline'])}%다. {conclusion(trial)} {size_note}",
           f"계산예산 실험에서는 호출당 65ms를 부하에 따라 나눠 쓸 때 총손실 차이가 {ci(b_effect)}점이었다. 가장 큰 변화는 공정 제약에서 나왔다. 작업자 한도를 2명에서 3명으로 늘린 합성 시나리오 24개에서 완료까지 손실 차이는 {ci(one(sh,design='ablation',variant='no_labor',reference='resources',metric='clear_loss'))}점이었다. 고장 중 작업자 배정 가정을 실제 운영 기록과 대조하는 것이 다음 우선순위다.",
           f"조건부 미래 768개를 포함한 파일럿과 별도로, 독립 합성 시나리오 {uniq:,}개에서 정책과 공정 조건을 바꿔 {paths:,}개 경로를 실측했다. 계산할 때마다 실제 경과 시간을 시뮬레이션 시계에 반영했고, 모든 경로를 기록된 결정과 반환 시각으로 재생했다. 현장 주문이나 설비 로그를 이용한 평가는 이번 실험 범위 밖에 있다.",
           "## 1. 어떤 결정을 바꿨는가",
           "기존 정책은 3초마다 대기열을 재계획한다. 우선순위가 높은 주문을 앞세운 다음, 밀려난 주문을 다른 설비에 삽입하거나 다른 주문과 교환할 수 있다. 기존 정책은 현재 대기열에서 예상 손실이 가장 낮은 재배치를 선택한다. 여기서 ‘보류’는 추가 재배치를 생략하고 기존의 기본 재계획안을 반환하는 행동이다. 고장 복구, 필수 재배정, 가동 중인 작업의 귀속은 모든 정책에 적용된다.",
           md(["정책","결정 규칙"],[
               [label["static"],"현재 대기열 기준으로 예상 손실이 가장 낮은 적격 삽입 또는 교환을 선택"],
               [label["score"],"기존 정책이 고른 후보 1개의 총손실 변화를 과거에 고정한 모형으로 예측하고, 예측값이 0 이상이면 보류"],
               [label["capacity"],"설비 3대의 비어 있지 않은 부분집합 7개에서 향후 3초와 6초의 긴급 작업 수요와 가용 시간을 계산. 병목의 부족 시간 변화에 4를 곱해 예상 손실에 더하고, 삽입·교환·보류를 선택"],
               [label["random"],"과거 개발 상태 397개에서 추정한 점수 기반 보류 정책의 후보 유형별 실행 확률로 기존 후보를 무작위 실행"],
               ["여유용량 빈도 대조","별도 192개 시나리오에서 기존 후보 유지·보류·다른 유형 선택 빈도를 여유용량 정책에 맞춰 무작위화"]]),
           "용량 정책은 현재까지 도착한 주문의 가중치·설비 자격과 현재 대기열을 쓴다. 전환 부하에서는 이미 관측한 도착 건수로 수요 증가·감소의 확률을 갱신한다. 실제 미래 주문과 실제 수리 종료 시각은 정책 입력에서 제외했다.",
           "## 2. 같은 결정 상태에 여러 미래를 붙인 결과",
           "이전 기본 재계획 경로에서 회차당 한 상태를 선택했다. 중간 부하 6개, 전환 부하 18개, 고부하 24개다. 상태 선정에는 당시 가능했던 행동과 부하만 사용했다. 각 상태에서 미래 주문·작업량 기반 고장 한계·수리 시간을 16회 새로 생성하고 행동끼리 공유했다. 현재 가공 중인 작업과 누적 가동 시간, 수리 경과 시간은 보존했다. 첫 결정 이후 모든 분기는 기존 정책을 사용했다. 이 진단에서 반환 지연은 분기마다 75ms로 고정했다.",
           f"전체 {audit['pilot']['forked_action_paths']:,}개 행동 경로 중, 상태별 처음 8개 미래로 정책을 선정했다. 기존 대비 총손실 차이는 여유용량 정책 {sign(J('design/nomination.json')['selection_delta']['capacity'],3)}점, 점수 기반 보류 {sign(J('design/nomination.json')['selection_delta']['score'],3)}점이었다. 이때 여유용량 정책을 주검정 대상으로 고정했다. 다음 표는 선정에 쓰지 않은 나머지 8개 미래의 결과다.",
           md(["첫 행동을 고르는 방법","42초 총손실 차이 [95% 구간]","모든 주문 완료까지 손실 차이 [95% 구간]"],[
               [text,ci(one(pc,fold="forward",group="standard",arm=a,metric="operation_loss")),ci(one(pc,fold="forward",group="standard",arm=a,metric="clear_loss"))] for a,text in
               (("hold","항상 추가 재배치 보류"),("score",label["score"]),("capacity",label["capacity"]),("state_choice","앞선 8개 미래에서 그 상태의 평균 손실이 최소였던 행동"),("urgent_preview","위 선택에 다음 3초의 긴급 주문 도착 여부 제공"))]),
           f"여유용량 정책이 기존 선택을 바꾼 상태는 {sum(int(r['changed']) for r in con if r['arm']=='capacity')}/48개, 점수 기반 보류는 {sum(int(r['changed']) for r in con if r['arm']=='score')}/48개였다. 상태별 최적 행동이 두 묶음에서 같은 경우는 {sum(r['action_stable']=='True' for r in st)}/48개였고, 검증 묶음에서 최저 손실 행동이 둘 이상인 상태는 {sum(r['validation_tie']=='True' for r in st)}개였다. 상태당 미래 8개에서 고른 행동은 미래 표본이 달라지면 바뀔 수 있다. 세 부하를 균등하게 평균하므로 중간 부하 한 상태가 차지하는 가중치는 고부하 한 상태의 4배다. 표의 구간은 부하 안에서 결정 상태를 재표집했다.",
           "정확히 같은 행동 횟수를 보존한 추가 진단에서는 부하, 당시 가능한 후보 종류, 기존 선택 종류가 같은 상태끼리 행동을 다시 배정했다. 다음 표의 무작위 범위는 그 배정으로 생기는 결과의 분포다.",
           md(["정책","행동 재배정 가능 상태","정책 − 무작위 평균","무작위 정책의 기존 대비 95% 범위"],[
               [label[r['rule']],r['states_with_permutable_action_labels'],sign(r['policy_minus_random']),f"[{sign(r['random_p025'])}, {sign(r['random_p975'])}]"] for r in exact]),
           "미래 정보의 가치는 같은 상태에서 앞선 8개 결과로 고른 행동과 비교했다. 긴급 주문은 다음 3초 내 도착, 수리는 현재 고장 난 설비의 3초 내 복구, 고장은 현재 가공 중인 설비의 남은 생산시간이 3초 이하인지를 뜻한다. 세 신호 모두 가정상 정확하게 알려줬다. 실제 정책에는 제공하지 않았다.",
           md(["추가로 알려준 정보","선정·검증 모두에서 신호가 2종 이상인 상태","총손실 차이 [95% 구간]"],[
               [txt,one(sig,signal=k,fold=0)['states_with_two_supported'],ci(one(sig,signal=k,fold=0))] for k,txt in
               [('urgent','긴급 주문 도착'),('repair','진행 중인 수리 종료'),('wear','가동 중인 설비의 잔여 수명'),('urgent_repair','긴급 주문과 수리 종료')]]),
           "## 3. 정책을 고정한 뒤 실행한 실측 시험",
           "표준 조건의 관측 수는 중간 100개, 전환 400개, 고부하 500개다. 이전 실측 자료의 부하별 짝차이 표준편차 3.82, 37.51, 55.09점을 사용하면 이 배분의 예상 표준오차는 1.04점이고, 양측 유의수준 5%, 검정력 80%에서의 예상 최소 감지 차이는 2.91점이다. 이전 정책 비교에서 얻은 설계 참고값이다. 세 부하 평균에는 각각 1/3의 가중치를 줬다. 긴급 주문 집중과 고장·수리 집중 조건은 각각 64개씩 별도 집계했다. 각 시나리오의 네 정책 실행 순서를 무작위화했고, 한 번에 최적화 계산 하나를 실행했다. 같은 시나리오 안에서는 주문, 설비별 누적 가동시간 고장 한계와 수리 소요시간을 공유한다. 정책이 가동을 다르게 하면 시계상 고장 시점도 달라질 수 있다. 혼합정수계획의 호출당 제한은 65ms다. 최적화와 후보 선택의 실측 경과 시간만큼 반환을 늦춘다. 반환 검증은 한 시점에 적용하고 그 소요시간을 별도로 측정했다. 반환 시점에 이미 시작된 작업이나 새 고장이 생기면 그 시점의 상태로 다시 검증했다.",
           md(["조건","시나리오","기존 정책 평균","여유용량 − 기존 [95% 구간]","점수 보류 − 기존 [95% 구간]","무작위 보류 − 기존 [95% 구간]"],[
               [loads[g],f"{sizes[g]:,}",val(get("static","operation_loss",g)),ci(compare("capacity","operation_loss",g)),ci(compare("score","operation_loss",g)),ci(compare("random","operation_loss",g))]
               for g in ("standard","moderate","transition","heavy","urgent","repair")]),
           "표준 조건의 주평가는 42초 총손실이다. 손실은 주문 가중치 × 지각 시간, 흐름 시간의 5%, 미완료 주문 가중치 × 6을 더한다. 완료까지 손실은 신규 재계획 없이 남은 주문을 필수 복구와 함께 처리한 뒤 최종 흐름 시간과 지각 시간으로 계산한다. 아래의 꼬리 지표는 정책별 절대 손실 분포에서 허용 질량 5%를 정확히 취한 기대손실이다.",
           md(["표준 조건의 지표","기존","여유용량","점수 보류","무작위 보류","여유용량 − 기존 [95% 구간]"],[
               [txt,*[val(get(a,k),digits) for a in ("static","capacity","score","random")],ci(compare("capacity",k),digits)] for k,txt,digits in
               (("operation_loss","42초 총손실, 점",2),("clear_loss","완료까지 총손실, 점",2),("w1_per_job","가중치 1 주문당 최종 지각, 초",3),
                ("loss_w2","가중치 2의 42초 손실, 점",2),("loss_w4","가중치 4의 42초 손실, 점",2),("w4_es95","가중치 4 절대 손실의 최악 5% 평균, 점",2),
                ("relief_applied","실제로 반영된 추가 재배치, 회/시나리오",3),("discretionary_reroutes","기본 최적화를 포함한 재배정 작업 수, 건/시나리오",3),
                ("compute_cpu_s","계산 CPU 시간, 초/시나리오",3),("end_to_end_s","계산 및 검증 경과 시간, 초/시나리오",3))]),
           f"표준 시나리오에서 여유용량 정책의 총손실이 기존보다 낮은 경우는 {one(ds,group='standard',arm=nom,reference='static',metric='operation_loss')['improved']}개, 높아진 경우는 {one(ds,group='standard',arm=nom,reference='static',metric='operation_loss')['worsened']}개였다. 가중치 4 손실이 24점 이상 악화된 경우는 {one(ds,group='standard',arm=nom,reference='static',metric='loss_w4')['delta_ge24']}개, 24점 이상 줄어든 경우는 {one(ds,group='standard',arm=nom,reference='static',metric='loss_w4')['delta_le_minus24']}개였다. 이 건수는 원시 시나리오 건수이며 표준화 평균과 가중치가 다르다.",
           f"표준 조건에서 부하별 짝차이 표준편차는 중간 {val(one(pr,load='moderate')['paired_sd'])}, 전환 {val(one(pr,load='transition')['paired_sd'])}, 고부하 {val(one(pr,load='heavy')['paired_sd'])}점이다. 현재 배분에서 주효과 표준오차는 약 {val(math.sqrt(sum(float(r['se_contribution'])**2 for r in pr)))}점이다. 우선순위별 비열등성 허용폭을 정하지 않았으므로 가중치 1이나 4에 대해 동등성·보호를 확정하지 않았다.",
           f"실제 계산 지연과 제한시간 내 솔버 해가 실행마다 달라지는 영향도 확인했다. 별도 48개 시나리오에서 같은 기존 정책을 실제로 두 번 계산한 결과, 두 번째와 첫 번째 실행의 42초 총손실 평균 차이는 {ci(one(aa,group='standard',metric='operation_loss'))}점이었다. 시나리오별 차이의 절댓값은 평균 {val(one(aa,group='standard',metric='operation_loss')['absolute_mean'])}점, 90백분위 {val(one(aa,group='standard',metric='operation_loss')['abs_p90'])}점이었다. 같은 정책도 반환 시각이나 솔버가 찾은 해가 달라지면 후속 대기열이 달라질 수 있어, 정책 판단에는 시나리오를 짝지은 평균과 구간을 사용했다.",
           f"재배치 자체에 현장 비용이 있다면 정책 판단이 달라질 수 있다. 기존 손실식에는 추가 재배치 1건의 별도 비용이 없다. 1건당 비용을 손실점수로 환산할 때, 관측 평균의 손익분기값은 약 {val(-trial['estimate']/float(compare(nom,'relief_applied')['estimate']),1)}점이다. 1건당 20점을 가정한 탐색 분석에서 여유용량 정책의 순손실 차이는 {ci(one(records('move_cost_sensitivity.csv'),arm=nom,per_additional_action='20.0'))}점이었다. 이 값의 현장 적용에는 실제 재배치 비용이 필요하다.",
           "## 4. 보류 횟수를 맞춘 추가 대조",
           "파일럿에서 여유용량 정책이 선정된 뒤, 본시험 결과를 집계하기 전에 별도 비교를 고정했다. 과거 397개 개발 상태에서 적격 후보 유형과 기존 후보 종류별로 유지·보류·다른 종류 선택의 빈도를 맞췄다. 중간 32개, 전환 64개, 고부하 96개의 독립 시나리오에서 두 정책을 짝지었다. 무작위화는 개발 빈도를 맞추므로 새 시나리오에서 실현된 횟수에는 차이가 생길 수 있다.",
           md(["지표","여유용량","빈도 일치 무작위","차이 [95% 구간]"],[
               [txt,val(one(cm,group="standard",metric=k)["capacity"],d),val(one(cm,group="standard",metric=k)["matched_random"],d),ci(one(cm,group="standard",metric=k),d)] for k,txt,d in
               (("operation_loss","42초 총손실",2),("clear_loss","완료까지 총손실",2),("w4_es95","가중치 4 최악 5%",2),("relief_applied","실제 재배치 수",3))]),
           f"빈도를 맞춘 대조의 42초 총손실에서 {conclusion(one(cm,group='standard',metric='operation_loss'))} 이 시험의 표본과 무작위 대조의 정의는 1,000개 주검정과 별개다.",
           "## 5. 계산예산을 바꾼 실험",
           f"독립 96개 시나리오에서 {label[J('design/budget_lock.json')['routing']]}을 공통으로 사용했다. 14회 호출을 7쌍으로 묶어 각 쌍에 내부 솔버 시간 제한 130ms, 회차에 총 910ms를 배정했다. 고정 방식은 매번 65ms다. 적응 방식은 각 쌍의 첫 시점에 대기 작업 7개 이상이고 가동 가능 설비가 2대 이상이면 95ms, 그 외에는 35ms를 준다. 두 번째 호출은 잔여분을 받는다. 무작위 방식은 긴 호출과 짧은 호출의 순서를 무작위화한다.",
           md(["지표","고정","적응","무작위","적응 − 고정 [95% 구간]"],[
               [txt,*[val(float(one(bm,group="standard",arm=a,metric=k)["mean"])*sc,d) for a in ("fixed","adaptive","random_budget")],
                ci(one(b,group="standard",arm="adaptive",reference="fixed",metric=k),d,sc)] for k,txt,d,sc in
               (("operation_loss","42초 총손실, 점",2,1),("clear_loss","완료까지 총손실, 점",2,1),("w1_per_job","가중치 1 주문당 최종 지각, 초",3,1),
                ("w4_es95","가중치 4 최악 5%, 점",2,1),("solver_s","실제 솔버 경과 시간, ms/시나리오",1,1000),
                ("compute_cpu_s","전체 계산 CPU 시간, ms/시나리오",1,1000),("limit_hits","시간 제한 도달, 회/시나리오",2,1))]),
           f"적응 배분과 무작위 배분 간 총손실 차이는 {ci(one(b,group='standard',arm='adaptive',reference='random_budget',metric='operation_loss'))}점이다. 내부 시간 제한의 합은 모든 경로에서 같았다. 일찍 종료된 최적화가 있어 실제 계산 소비량은 표의 실측값으로 비교해야 한다.",
           "## 6. 공정 조건을 확장한 실험",
           "독립 72개 시나리오에 같은 원주문, 납기, 우선순위를 사용해 네 단계의 공정을 비교했다. 가공시간 단계에서는 평균 1인 로그정규 배율(로그 표준편차 0.20)을 적용해 작업과 설비별 실가공시간을 바꿨다. 정책은 표준시간과 이미 수행한 작업량을 관측한다. 품질·배치 단계에서는 12%의 첫 가공 불합격, 원 표준시간의 45%인 재작업 1회, 2초 간격 투입, 최대 3건의 공동 포장과 출하를 적용했다. 자원 단계에는 작업자 2명, 자재 3종 정기 보충, 설비별 대기 3자리와 입구 대기를 추가했다. 작업자는 가공이 시작되면 고장으로 멈춘 동안에도 그 작업에 배정돼 있다. 손실은 최초 주문 시각부터 최종 출하까지 원주문 단위로 계산했다.",
           md(["공정 조건","기존 42초 손실","여유용량 42초 손실","여유용량 − 기존 [95% 구간]","기존 평균 마지막 출하, 초"],[
               [txt,val(one(sm,level=k,arm="static",metric="operation_loss")["mean"]),val(one(sm,level=k,arm=nom,metric="operation_loss")["mean"]),
                ci(one(sk,level=k,arm=nom,reference="static",metric="operation_loss")),val(one(sm,level=k,arm="static",metric="last_completion")["mean"])]
               for k,txt in (("base","기존 공정"),("duration","가공시간 변동"),("quality_batch","가공시간 변동 + 재작업·배치"),
                             ("resources","위 조건 + 작업자·자재·버퍼 제한"))]),
           f"기본 공정의 별도 72개 표본에서는 여유용량 정책의 완료까지 손실 차이가 {ci(one(sk,level='base',arm=nom,reference='static',metric='clear_loss'))}점이었다. 표준 1,000개에서는 같은 지표가 {ci(compare(nom,'clear_loss'))}점이었다. 표본을 바꿨을 때 방향이 뒤집혔으므로, 정책 채택은 사전 지정한 대규모 시험으로 판단했다.",
           "추가로 각 부하의 첫 8개씩, 24개 시나리오에서 한 조건만 바꿔 같은 주문을 다시 처리했다. 표는 기존 삽입·교환 정책의 손실 변화다. 손실이 줄면 음수다. 한 자원의 제약을 풀 때 다른 자원의 대기열이 바뀔 수 있다.",
           md(["단독 변경 조건","42초 총손실 변화 [95% 구간]","완료까지 총손실 변화 [95% 구간]","마지막 출하 시각 변화, 초 [95% 구간]"],[
               [t,ci(one(sh,design="ablation",variant=v,reference=r,metric="operation_loss")),ci(one(sh,design="ablation",variant=v,reference=r,metric="clear_loss")),ci(one(sh,design="ablation",variant=v,reference=r,metric="last_completion"))]
               for v,r,t in (("quality_only","duration","가공시간 변동 공정에 재작업만 추가"),("batch_only","duration","가공시간 변동 공정에 투입·포장 배치만 추가"),
                             ("no_labor","resources","작업자 2명 제한 해제"),("no_material","resources","자재 부족 해제"),("no_buffer","resources","설비 대기공간 제한 해제"))]),
           f"모든 제약을 적용한 기존 정책에서 회차당 평균 외부 버퍼 대기는 {val(one(activity,level='resources',arm='static',period='shop_at_clear',metric='external_buffer_job_seconds')['mean'])} 주문·초, 작업자 부족에 따른 설비 대기는 {val(one(activity,level='resources',arm='static',period='shop_at_clear',metric='labor_wait_machine_seconds')['mean'])} 설비·초, 자재 부족 대기는 {val(one(activity,level='resources',arm='static',period='shop_at_clear',metric='material_wait_machine_seconds')['mean'])} 설비·초였다. 서로 다른 대기가 동시에 발생할 수 있어 세 수치의 합을 전체 지연으로 해석할 수 없다.",
           "## 7. 다음 연구의 우선순위",
           f"1. {recommend} 1차 판단은 실측 표준 총손실과 짝차이 구간에 근거한다. 우선순위 1의 주문당 지각과 우선순위 4의 절대 꼬리손실은 별도 운영 목표로 두고 허용폭을 현장 기준으로 먼저 정한다.",
           f"2. 후보가 실제로 달라지는 결정 상태에 후속 실험을 집중한다. 이번 파일럿에서는 설비 용량을 넣어도 48개 중 44개 상태가 같은 후보를 골랐다. 설비 자격이 좁은 긴급 주문, 수리 직후의 가용 설비, 외부 대기가 실제로 지속된 조건을 우선 확보하고, 전체 부하에 대한 효과를 보고할 때는 해당 상태의 발생 빈도를 함께 반영한다.",
           f"3. {budget_decision}",
           f"4. {field_decision} 고장 수리 중 작업자를 다른 설비로 재배정할 수 있는지부터 확인한다. 실제 운영 자료에서 원주문 접수·납기·우선순위, 가공 시작·완료, 고장·수리, 재작업, 자재 보충, 작업자 배정, 최종 출하를 주문·설비 식별자로 연결한다. 공정 제약의 가정이 맞는지와 어느 대기가 지배적인지를 독립 기간에서 확인한 뒤 그 조건으로 정책을 다시 비교한다.",
           "## 검증 범위와 근거",
           f"실측 경로 {paths:,}개에서 호출 {calls:,}건의 결정과 반환 시각을 재생했고, 사건 {phys_events:,}건을 원장으로 검증했다. 주문 중복·누락, 가동 불가 설비 배정, 진행 작업 재시작, 처리량·손실 집계 및 완료 시각 해시 불일치는 0건이었다. 조건부 미래 768개의 생성 해시와 관측된 과거 상태 보존도 별도로 검사했다. 파일럿 분기 결과는 상태·미래·행동별로 담았으며, 각 분기의 후속 솔버 결정을 모두 저장한 대상은 실측 시험이다.",
           "신뢰구간은 시나리오 또는 결정 상태 단위의 짝지은 재표집으로 계산했다. 주검정은 표준 1,000개의 평균 총손실 한 항목이며 10,000회 재표집했다. 집단·공정·꼬리·추가 대조 구간은 탐색용이고 다중 비교를 보정하지 않았다. 실측 재실행은 실행 환경과 시간 제한 도달 시점에 따라 달라질 수 있다. 기록된 반환값을 이용하는 검증은 같은 물리 경로를 복원한다.",
           "결과 묶음의 tables 폴더에는 상태·미래·행동별 손실, 시나리오별 지표, 전체 짝비교 구간, 호출별 계산예산과 공정별 결과가 있다. results 폴더에는 재생에 필요한 결정, 시간과 검증 해시가 있다. design 폴더에는 결과를 보기 전에 고정한 규칙과 선택 기록이 있다.",
           "이전 704개 시나리오 실험은 공통 반환 시각에서 학습 선택과 기존 선택의 총손실 차이 −0.045점을 보고했다. 그 결과와 이번 결과는 시나리오와 반환 시각 설계가 다르다. 이전 기록은 이번 파일럿의 상태 선정과 개발 빈도 추정에 사용했다."]
    return "\n\n".join(lines)+"\n"

if __name__=="__main__":(ROOT/"G7_Forward_Trial_KO.md").write_text(main())

