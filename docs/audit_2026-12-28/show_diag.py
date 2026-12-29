import json, sys
d = json.load(open(sys.argv[1]))["B"]
print(len(d), "entries")
for k, v in d.items():
    row = []
    for t, r in v.items():
        row.append(t + ": " + "  ".join(f"{p[:7]} {x['pooled']:.3f}/{x['macro_per_scene']:.3f}" for p, x in r.items()))
        if t == "rodeo":
            row.append(f"[contact w/o pile500 {r['contact']['pooled_without_pile500']:.3f}, pile500 share {r['contact']['pile500_share_of_pairs']:.2f}]")
    print(f"{k:38s}", " | ".join(row))
