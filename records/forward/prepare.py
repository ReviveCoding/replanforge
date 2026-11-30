"""Select simple-path anchors from archived metadata; derive a random action-rate control on older development data."""
import csv, gzip, io, zipfile, sys
from collections import defaultdict,Counter
from base import *

def prepare(archive):
    with zipfile.ZipFile(archive) as z:
        choices=defaultdict(list)
        with z.open("analysis/opportunities.csv") as f:
            for r in csv.DictReader(io.TextIOWrapper(f)):
                if r["arm"]=="static" and r["load"] in LOADS:
                    choices[r["load"],r["group"]].append((int(r["seed"]),int(r["call"])))
        states=[]
        for load,n in zip(LOADS,(6,18,24)):
            pools={g:sorted(choices[load,g],key=lambda v:fixed_hash("anchor",load,*v)) for g in GROUPS}
            used=set();chosen=Counter()
            while len(used)<n:
                available=[g for g in GROUPS if any(seed not in used for seed,_ in pools[g])]
                g=min(available,key=lambda group:(chosen[group],GROUPS.index(group)))
                seed,idx=next(x for x in pools[g] if x[0] not in used)
                used.add(seed);chosen[g]+=1
                b=json.loads(gzip.decompress(z.read(f"blocks/{load}_{seed}.json.gz")))
                states.append(dict(load=load,seed=seed,call=idx,group=g,history=b["measured"]["simple"]["records"][:idx+1]))
        write_gz(ROOT/"data/anchors.json.gz",states)
        counts=defaultdict(Counter)
        for n in z.namelist():
            if not n.startswith("development/") or not n.endswith(".json.gz"):continue
            b=json.loads(gzip.decompress(z.read(n))); by=defaultdict(list)
            for row in b["rows"]:
                if row["representative"]:by[row["call"]].append(row)
            for rows in by.values():
                # Representatives have rank (projected_total, projected lower cost, kind, dest, slot).
                # Primary and secondary projected costs are recoverable from total minus w4.
                o=min(rows,key=lambda r:(r["x"]["projected_total"],r["x"]["projected_total"]-r["x"]["projected_high"],r["kind"],r["dest"],r["slot"]))
                g=names(rows);counts[g]["n"]+=1
                counts[g]["score"]+=int(predictions(o,MODEL)[0]<0)
        save_json(ROOT/"design/frequency.json",dict(counts=counts,act={g:v["score"]/v["n"] for g,v in counts.items()}))
    save_json(ROOT/"design/protocol.json",{
      "upstream_sha256":hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
      "pilot":"One archival simple-path state per tape. Blind to costs. 6 moderate, 18 transition, 24 heavy. Rotate family to balance when feasible. 16 independent futures per state, 0..7 selection, 8..15 internal check. One action then incumbent replans with identical 75ms return schedule in all arms. Primary 42s total loss; clearance and priority metrics secondary. Reversing eight-draw folds and a two-stratum information signal are diagnostics.",
      "selection":"On selection futures only, standardize three loads equally. If the prespecified 7-subset capacity policy beats both static and score on average 42s loss, nominate capacity. Otherwise nominate incumbent-score deferral. Either nomination tested against static on fresh tapes; all four distinct arms measured.",
      "standard":{"moderate":[710001,100],"transition":[720001,400],"heavy":[730001,500]},
      "stress":{"urgent":[740001,64],"repair":[750001,64]},
      "primary":"Nominated minus incumbent static mean 42s loss, equal weights over three loads, paired stratified percentile bootstrap 95% with 10000 replicates. Improvement requires upper bound below 0. Hold capacity and job-class/tail outcomes descriptive without prespecified noninferiority margins. One primary only.",
      "secondary":"Clearance total loss; clear w1 tardiness per w1 admission as unweighted mean of stratum-specific ratios of sums; w2 loss; w4 absolute 95% upper expected shortfall from entire equal-load mixture with fractional quantile mass. Moves and actual solver/compute CPU, validation and total wall times measured. Independent stress results by design.",
      "budgets":"Fresh separate 32 per standard load, three policies fixed/adaptive/random. 7 pairs of calls with 130ms combined internal solve time limit each. On first call adaptive uses 95ms if waiting>=7 and >=2 machines up, otherwise 35ms. Second gets remainder. Random chooses short/long each pair via fixed hash. Report actual time separately. Chosen routing policy if primary passes, else static.",
      "extensions":"Fresh separate 24 per standard load, matched static and nominated policy. Nested synthetic processing variation, quality rework and input batch releases, then finite labor/material stock/input buffers, using same original orders per combination. Evaluate 42s and clearance in original customer order units. Independent of trial seeds.",
      "seeds":"Budget 760001 + 1000*load_index + offset. Extensions 770001 + 1000*load_index + offset. Arm and tape order randomized deterministically, one active solver at once."
    })
if __name__=="__main__":prepare(sys.argv[1])

