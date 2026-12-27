"""Fill the supplied template with the held-out results. python -m gpcoin.experiments.make_slides TEMPLATE OUT"""
import copy, os, sys
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
from gpcoin.experiments import harness as H

A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"; F = os.path.join(H.ROOT, "results", "figures")
P = Presentation(sys.argv[1]); S = list(P.slides); by = lambda s, i: next(x for x in S[s - 1].shapes if x.shape_id == i)


def put(s, i, lines, size=None, box=None, bold0=False):
    """Replace the text of shape i on slide s, keeping the template's paragraph style; one paragraph per line."""
    sh = by(s, i); tx = sh._element.txBody; ps = tx.findall(A + "p"); proto = copy.deepcopy(ps[0]); [tx.remove(p) for p in ps]
    for k, l in enumerate([lines] if isinstance(lines, str) else lines):
        p = copy.deepcopy(proto); rs = p.findall(A + "r"); [p.remove(r) for r in rs[1:]]; rs[0].find(A + "t").text = l; tx.append(p)
        d = p.find(A + "pPr").find(A + "defRPr"); q = copy.deepcopy(d); q.tag = A + "rPr"; q.set("lang", "en-GB")
        if size: q.set("sz", str(int(size * 100))); d.set("sz", str(int(size * 100)))
        if bold0 and l.endswith(":"): q.set("b", "1")
        o = rs[0].find(A + "rPr"); rs[0].remove(o) if o is not None else None; rs[0].insert(0, q)
    if box: sh.left, sh.top, sh.width, sh.height = [Pt(v) for v in box]


def drop(s, *ids): [by(s, i)._element.getparent().remove(by(s, i)._element) for i in ids]


def pic(s, name, x, y, w, alt):
    q = S[s - 1].shapes.add_picture(os.path.join(F, name + ".png"), Pt(x), Pt(y), width=Pt(w)); q._element.nvPicPr.cNvPr.set("descr", alt); q.name = name; return q


def move(s, i, box): sh = by(s, i); sh.left, sh.top, sh.width, sh.height = [Pt(v) for v in box]


foot = {1: "Simulation study, 27 December 2026. Seeds, sources and caveats are on each slide.", 2: "Sources: earlier gpcc/HANDBACK.md (prior results); gpcoin/PREREGISTRATION.md; gpcoin/envs/FROZEN.md",
        3: "results/metrics/heldout_e2.csv (10 seeds), heldout_e2t.csv (6 seeds). Run shown: two masses, first held-out seed (100).", 4: "results/metrics/heldout_novelty_events.csv (10 seeds), heldout_e3l.csv (6 seeds)",
        5: "results/metrics/heldout_e2.csv, 10 seeds; lines are 95% paired t intervals. Reset GP is told when the mechanism switches.", 6: "results/metrics/heldout_e5.csv (10 seeds, known contexts), heldout_e5i.csv (6 seeds, inferred contexts)",
        7: "results/metrics/heldout_e6.csv, heldout_e7.csv (6 seeds; 95% intervals), runtime_alone.csv (3 seeds, timed alone on this PC)", 8: "Settings: configs/frozen.json, commit 5db3d3d. Verdicts: results/metrics/heldout_verdicts.csv; docs/critic/critic_final.md"}
for n in range(1, 9): put(n, 3, "TIMESCALES OF LEARNING  /  GP–COIN  /  RESULTS"); put(n, 7, foot[n], size=10.5, box=(48, 512, 800, 17)); put(n, 8, f"{n:02d}")

put(1, 4, "GP–COIN: cumulative learning of dynamics"); put(1, 5, "Can contextual inference organise the learning of general functions?")
put(1, 11, ["Organises knowledge", "Creates, recalls and updates memories without being told the context"]); put(1, 14, ["Represent knowledge", "Each memory is a learned dynamics function with uncertainty"]); put(1, 17, ["Uses knowledge", "A predictive controller plans with the inferred memory"])
put(1, 18, "Answer: it learns, recalls and runs in real time. Memory cut cost on two of four plants, but we found no control advantage over simpler context rules.", size=19, box=(49, 432, 864, 56))

put(2, 4, "Starting evidence and the new experiments"); put(2, 5, "Prior results, from the earlier December study. It had good GP models but no complete COIN.")
put(2, 18, "New in this study"); put(2, 19, ["The complete model starts with no memories, no labels and no context count.", "Four simulated plants: cart-pole, two coupled masses, strong nonlinear spring, near-linear pendulum.", "Mechanisms never used for tuning, 10 random seeds, analysis plan fixed before the final runs."], size=17, box=(49, 356, 864, 90)); put(2, 20, "The three numbers above are prior results, not new validation.", size=12, box=(49, 466, 864, 18))

put(3, 4, "Learning from scratch: it finds and recalls memories"); put(3, 5, "No context count, no labels. It can store one mechanism several times: here D is in memories 4, 7 and 8.")
drop(3, 10, 11); pic(3, "fig3_cold_start", 47.5, 162, 586, "One held-out run. True mechanism per trial, probability of each memory at the end of each trial, and probability of a new memory after five samples.")
put(3, 13, "What the 10 seeds show"); put(3, 14, ["Exact on the spring and pendulum: 5 memories for 5 mechanisms.", "Too many on two masses (8) and cart-pole (9).", "When contexts follow an order, it learns it: 0.6 to 0.7 nats per trial better than stickiness alone.", "That gave no reliable control gain."], size=16)

put(4, 4, "Novelty: it separates and recalls, but rarely merges"); put(4, 5, "Conflicting dynamics never overwrote A. Small variations mostly got their own memory.")
drop(4, 10, 11); pic(4, "fig4_novelty", 47.5, 162, 586, "Counts out of ten runs of five memory events on four plants. All separations and recalls are 10 of 10. The near variant was stored with A in 9 of 10 runs on two masses and never on the other plants.")
put(4, 13, "Limits"); put(4, 14, ["A simple hard rule recalled A at the same cost.", "With 3% outlier samples, one mechanism became 7 to 12 memories. The model has no outlier handling yet.", "On cart-pole the GP is overconfident: its 90% interval covers 69% after 128 samples."], size=16)

put(5, 4, "Memory helped on two of four plants"); put(5, 5, "Against relearning from zero, cost fell 25% on two masses and 7% on cart-pole. In 0.5 s trials the gain mostly vanished.")
drop(5, 10, 11, 13, 14); move(5, 9, (47, 162, 521, 313)); move(5, 12, (582, 162, 331, 313)); pic(5, "fig5a_costs", 52, 165, 511, "Tracking cost relative to the true-dynamics controller for seven methods on four plants with 95 percent intervals."); pic(5, "fig5b_returns", 582.5, 165, 330, "Cumulative cost in the two seconds after a mechanism returns, for two masses and the strong spring.")

put(6, 4, "BODY–HEAD: no reliable benefit from sharing"); put(6, 5, "INCONCLUSIVE. Sharing changed little, and prediction was 31% worse on the pendulum with 8 to 16 samples.")
drop(6, 10, 11, 13, 14); pic(6, "fig6a_transfer", 47.5, 162, 431, "Prediction error against number of samples of a new mechanism for separate, latent and body-head GPs on four plants."); pic(6, "fig6b_schedule", 495.5, 162, 417, "Cost change of four body learning schedules against separate GPs on three plants. All intervals include zero.")

put(7, 4, "Drift, decision rules and speed"); put(7, 5, "Only the speed result is clear. Left of the dashed line means lower cost.")
for ci, ti, bi, x, t, name, cap, alt in ((9, 10, 11, 47, "Drift model: NOT SUPPORTED", "fig7a_drift", ["Letting memories drift did not lower cost, even when the plant drifted."], "Cost change from the drift model in six conditions."),
                                         (12, 13, 14, 341, "Decision rule: INCONCLUSIVE", "fig7b_rules", ["No rule clearly beat using the most probable memory."], "Cost change of two decision rules against the most probable memory."),
                                         (15, 16, 17, 636, "Speed: SUPPORTED", "fig7c_runtime", ["95% of steps took under 5 ms, or 19 ms with the expected-cost rule."], "Milliseconds per control step against the 50 millisecond limit.")):
    put(7, ti, t, size=16, box=(x + 14, 172, 255, 24)); put(7, bi, cap, size=14, box=(x + 14, 418, 250, 50)); pic(7, name, x + .5, 206, 276, alt)

put(8, 4, "Verdict and next decision"); put(8, 5, "GP–COIN works in real time. Memories help on some plants; the full inference added no control gain.")
for i, (x, w) in {9: (47, 277), 12: (341, 277), 15: (636, 277)}.items():
    move(8, i, (x, 152, w, 274)); move(8, i + 1, (x + 18, 166, w - 36, 28)); move(8, i + 2, (x + 18, 202, w - 36, 215))
put(8, 10, "Supported"); put(8, 11, ["Correct: checked against exact solutions, key results recomputed independently.", "Learns the order of contexts (prediction only).", "Real time on this PC.", "One-step prediction: nonlinear GPs beat linear models on all plants."], size=15)
put(8, 13, "Not supported or open"); put(8, 14, ["Useful memory: two of four plants, but the plan asked for three.", "No control gain over a hard rule.", "Drift model: not supported.", "Inconclusive: sharing, decision rules, context discovery.", "NOT TESTED: switches within a trial, partial observation, exploration, hardware."], size=15)
put(8, 16, "Next decision"); put(8, 17, ["Work on the first moments of a trial: about 90% of the remaining cost came from starting with the wrong memory (exploratory).", "Add outlier handling and better GP calibration.", "Pause drift and BODY–HEAD."], size=15)
put(8, 18, "For the paper: Xu et al. (NeurIPS 2020) already combine online GP memories, context inference and control. The novelty must be the evidence on when memory and inference matter.", size=15, box=(49, 436, 864, 50))

notes = ["COIN decides which memory applies, Gaussian processes store what was learned, and a predictive controller uses it. The question is whether these work together, and whether each part earns its place.",
         "The three numbers are from the earlier December study and are only the starting point. The new study builds the complete model and tests it on mechanisms that were never used for tuning.",
         "Top row: the truth, hidden from the learner. Middle: which memory the model believes in. Bottom: how strongly it wants a new memory. It recalls A, B, C and E when they come back. D is stored three times, which is the over-splitting we see on two plants.",
         "A prime is a small change of A, R adds friction, D is the opposite dynamics. Separation and recall worked in every run. Reuse for small variations happened only on two masses. Outliers are the clearest weakness.",
         "Left: cost relative to a controller that knows the true dynamics; 1 is perfect. The best simple learner is the cheapest linear or cubic learner on development data. Two masses gains most. On the strong spring relearning is fast, and starting with the wrong memory costs more than starting from nothing. With 0.5 second trials the benefit mostly disappears, and on two masses the controller itself fails.",
         "Left: contexts are known, so this tests sharing alone. The lines nearly overlap. Right: contexts are inferred and the body learns at different rates. All intervals include zero. Two masses is very variable, so this is not evidence of no effect.",
         "The two-mass rows are wide because the controller struggles there with short trials; in the decision-rule test that plant does not count. The ambiguous plant built for this question had too little to gain, so the question remains open.",
         "The preregistered overall label for useful memory is inconclusive, because the plan asked for three of four plants. The analysis of wrong starts was done after seeing the data and needs a new test."]
for s, t in zip(S, notes): s.notes_slide.notes_text_frame.text = t
P.core_properties.title = "GP–COIN results"; P.save(sys.argv[2])
