// New weekly sections (after Nov 18) in the house style of the running deck. Run: node build_new.js
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
const NAVY = "1B263B", BLUE = "2A6F97", GOLD = "E9B949", GREY = "9CA3AF", DGREY = "6B7280",
  LINE = "E5E7EB", BODY = "374151", WHITE = "FFFFFF", PALE = "EEF3F7", GOLDPALE = "FDF3D9", RESPALE = "EAF4EF", RESLINE = "2E8B57";
const H = "Cambria", B = "Calibri", FIG = "/home/claude/deck/figs/";
pres.defineSlideMaster({ title: "CONTENT", background: { color: WHITE }, objects: [],
  slideNumber: { x: 12.45, y: 7.1, w: 0.6, h: 0.3, fontFace: B, fontSize: 10, color: GREY, align: "right" } });
function txt(s, text, o) { s.addText(text, Object.assign({ isTextBox: true, fontFace: B, fontSize: 14, color: BODY, margin: 0, valign: "top" }, o)); }
function box(s, x, y, w, h, fill, line) { s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: line || fill, width: 0.75 }, rectRadius: 0.06 }); }
let SECTION = "";
function slide(title) {
  const s = pres.addSlide({ masterName: "CONTENT" });
  txt(s, title, { x: 0.6, y: 0.28, w: 12.1, h: 0.62, fontFace: H, fontSize: 25, bold: true, color: NAVY, valign: "middle" });
  txt(s, SECTION, { x: 0.6, y: 7.1, w: 9, h: 0.3, fontSize: 10, color: GREY, italic: true });
  return s;
}
function question(s, q, y = 1.02) {
  box(s, 0.6, y, 1.35, 0.42, NAVY);
  txt(s, "QUESTION", { x: 0.6, y, w: 1.35, h: 0.42, fontSize: 11, bold: true, color: WHITE, align: "center", valign: "middle" });
  txt(s, q, { x: 2.1, y, w: 10.6, h: 0.42, fontSize: 16, bold: true, color: NAVY, valign: "middle" });
}
function card(s, items, x = 0.6, y = 1.6, w = 4.6, h = 4.3, fs = 11.5) {
  box(s, x, y, w, h, PALE, LINE);
  const runs = [];
  items.forEach(([lab, body], i) => {
    runs.push({ text: lab, options: { bold: true, color: BLUE, fontSize: fs - 0.5, breakLine: true, paraSpaceBefore: i ? 6 : 0 } });
    (Array.isArray(body) ? body : [body]).forEach(b => runs.push({ text: b, options: { color: BODY, fontSize: fs, breakLine: true } }));
  });
  s.addText(runs, { isTextBox: true, x: x + 0.12, y: y + 0.08, w: w - 0.24, h: h - 0.16, fontFace: B, margin: 0, valign: "top" });
}
function bottom(s, result, tells, y = 6.0, h = 1.0, split = 7.45) {
  box(s, 0.6, y, split, h, RESPALE, RESLINE);
  s.addText([{ text: "RESULT  ", options: { bold: true, color: RESLINE, fontSize: 11 } }, { text: result, options: { color: NAVY, fontSize: 12 } }],
    { isTextBox: true, x: 0.72, y: y + 0.06, w: split - 0.24, h: h - 0.12, fontFace: B, margin: 0, valign: "middle" });
  box(s, 0.75 + split, y, 12.1 - split - 0.15, h, GOLDPALE, GOLD);
  s.addText([{ text: "WHAT IT TELLS US  ", options: { bold: true, color: "9A6B00", fontSize: 11 } }, { text: tells, options: { color: NAVY, fontSize: 12.5, bold: true } }],
    { isTextBox: true, x: 0.87 + split, y: y + 0.06, w: 12.1 - split - 0.4, h: h - 0.12, fontFace: B, margin: 0, valign: "middle" });
}
function img(s, name, x, y, maxW, maxH) {
  const p = FIG + name + ".png", buf = fs.readFileSync(p);
  const W = buf.readUInt32BE(16), Hh = buf.readUInt32BE(20);
  let w = maxW, h = w * Hh / W;
  if (h > maxH) { h = maxH; w = h * W / Hh; }
  s.addImage({ path: p, x: x + (maxW - w) / 2, y: y + (maxH - h) / 2, w, h });
}
function divider(part, title, sub) {
  const s = pres.addSlide(); s.background = { color: NAVY };
  txt(s, part, { x: 0.9, y: 2.0, w: 10, h: 0.6, fontSize: 20, color: GOLD, bold: true });
  txt(s, title, { x: 0.9, y: 2.6, w: 11.5, h: 1.5, fontFace: H, fontSize: 34, bold: true, color: WHITE });
  if (sub) txt(s, sub, { x: 0.9, y: 4.2, w: 11.5, h: 1.0, fontSize: 16, color: "C9D6E3" });
}
const hdr = (t, o = {}) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY }, fontSize: 12, align: "center", valign: "middle", ...o } });
const cell = (t, o = {}) => ({ text: t, options: { color: BODY, fontSize: 12, align: "left", valign: "middle", fill: { color: WHITE }, ...o } });
const cc = (t, o = {}) => cell(t, { align: "center", ...o });
const TB = { border: { type: "solid", pt: 0.75, color: LINE }, fontFace: B };
const note = (s, t, y = 6.5) => txt(s, t, { x: 0.6, y, w: 12.1, h: 0.5, fontSize: 11.5, color: DGREY, italic: true });
// one experiment slide: question, card on the left, figure on the right, result and what it tells us
function exp(title, q, items, fig, result, tells) {
  const s = slide(title); question(s, q); card(s, items); img(s, fig, 5.35, 1.6, 7.35, 4.3); bottom(s, result, tells); return s;
}
const MODEL = "Models: 67M-parameter translators, 4 encoder + 4 decoder layers, 2,560 MLP neurons per layer. Self = the largest group of neurons that fire together (|correlation| ≥ 0.2); task = all other working neurons.";

// =====================================================================================================  WEEK OF NOV 18
divider("Week of Nov 18", "Planning the multi-seed runs, and checking the definition of the self",
  "What was decided after the Nov 18 meeting, and a first check: is the self at threshold 0.2 real structure?");
SECTION = "Week of Nov 18 · planning and the threshold check";
{
  const s = slide("What we decided this week");
  s.addTable([
    [hdr("topic"), hdr("decision"), hdr("why")],
    [cell("Name of the baseline", { bold: true }), cell("The model trained on all three languages together is called “multitask”."), cell("Same word as the continual-learning literature.")],
    [cell("More seeds", { bold: true }), cell("Train a pilot with about 3 new seeds for each of: Hindi only · Hindi, Gujarati, Punjabi · Hindi, Chinese, Arabic."), cell("Until now each language set was one or two trained models. One model is not independent evidence.")],
    [cell("How to test importance", { bold: true }), cell("Lesion tests on a language the model has never seen, and on MANY checkpoints per model, not a few hand-picked ones."), cell("A new language is the cleanest test of “does the model need the self to learn”.")],
    [cell("Tokenizer", { bold: true }), cell("One shared tokenizer for all language sets in the next big run."), cell("So that differences between models cannot come from the vocabulary.")],
    [cell("Threshold of the self", { bold: true }), cell("Keep 0.2, but check what an untrained model looks like at 0.2, and repeat key results at other thresholds."), cell("0.2 was chosen by hand. A reviewer will ask.")],
    [cell("How runs are done", { bold: true }), cell("One command per run: tiny test first, then the full run, a summary, and an automatic push to GitHub. One standard setup block for every new machine."), cell("Fewer mistakes, nothing lost when a rented machine is destroyed.")],
  ], { x: 0.6, y: 1.1, w: 12.1, colW: [2.3, 5.6, 4.2], rowH: [0.38, 0.6, 0.8, 0.8, 0.6, 0.8, 0.95], ...TB });
  note(s, MODEL, 6.35);
}
exp("Check: an untrained model also has a big group at threshold 0.2",
  "Is a large co-firing group at threshold 0.2 something the model learned?",
  [["WHAT WE DID", "Found the largest co-firing group at many thresholds, from 0.05 to 0.95, in trained models and in the same models before any training."],
   ["MODELS AND LAYERS", "4 earlier models (Hindi only, multitask, related, distant), all 8 MLP layers. Activity recorded on FLORES sentences."],
   ["HOW TO READ IT", "Across: the threshold. Up: how much of a layer the largest group covers. Each point = average over models and the 8 layers."],
   ["ALSO CHECKED", "A threshold where an untrained model has NO big group is 0.30 to 0.40 (depends on the layer). There the self is 5 to 9% of a layer."]],
  "w1_threshold",
  "At 0.2 the largest group is 95% of a layer in an untrained model and 52% in a trained one. At 0.30 it is 7% and 10%.",
  "A big group at 0.2 is not proof of learned structure by itself. What the group DOES (persistence, lesions) has to carry the claim, and must hold at stricter thresholds.");

// =====================================================================================================  WEEK OF NOV 25
divider("Week of Nov 25", "A multi-seed pilot, and six lesion and freeze trials",
  "13 models, 30 phases each. Lesion or freeze the self, compare with the same number of task neurons, then let the model keep learning.");
SECTION = "Week of Nov 25 · multi-seed pilot, lesion and freeze trials";
{
  const s = slide("The pilot: 13 models, and the six trials run on them");
  txt(s, "Every trial compares the self with the SAME NUMBER of task neurons, in all 8 MLP layers, on every checkpoint from phase 4 on. Half of each layer is lesioned or frozen.", { x: 0.6, y: 1.0, w: 12.1, h: 0.6, fontSize: 14, bold: true, color: NAVY });
  s.addTable([
    [hdr("the 13 models"), hdr("how many"), hdr("training")],
    [cell("Hindi only (never switches)"), cc("4"), cell("30 phases of Hindi")],
    [cell("Related: Hindi, Gujarati, Punjabi"), cc("5"), cell("30 phases = 10 cycles of the three languages")],
    [cell("Distant: Hindi, Chinese, Arabic"), cc("4"), cell("30 phases = 10 cycles of the three languages")],
  ], { x: 0.6, y: 1.75, w: 5.6, colW: [2.6, 0.9, 2.1], rowH: [0.38, 0.45, 0.6, 0.6], ...TB });
  s.addTable([
    [hdr("trial"), hdr("what is done to the neurons"), hdr("then the model trains on")],
    [cc("A", { bold: true }), cell("Lesion (weights re-drawn, can relearn)"), cell("Indonesian, a language no model has seen")],
    [cc("B", { bold: true }), cell("Lesion"), cell("the next language of its own set")],
    [cc("C", { bold: true }), cell("Lesion"), cell("the same language it just trained")],
    [cc("alpha", { bold: true }), cell("Freeze (incoming weights cannot change)"), cell("Indonesian")],
    [cc("beta", { bold: true }), cell("Freeze"), cell("the next language of its own set")],
    [cc("gamma", { bold: true }), cell("Freeze"), cell("the same language it just trained")],
  ], { x: 6.4, y: 1.75, w: 6.3, colW: [0.8, 2.9, 2.6], rowH: [0.38, 0.45, 0.42, 0.42, 0.45, 0.42, 0.42], ...TB });
  bottom(s, "No model lost plasticity in 30 phases. The self is about half of each layer in all three sets, including Hindi only.",
    "Three new seeds per set make every result below a statement about several independently trained models.", 5.3, 0.95);
  note(s, "Every number on the next slides: extra loss in % of the same checkpoint trained the same way with nothing done to it (the baseline).", 6.4);
}
{
  const s = slide("Six trials: lesioning the self costs more. Freezing it does not");
  question(s, "Does disturbing the self hurt later learning more than disturbing the same number of task neurons?");
  s.addTable([
    [hdr("trial"), hdr("Hindi only\nself / task"), hdr("Hindi, Gujarati, Punjabi\nself / task"), hdr("Hindi, Chinese, Arabic\nself / task"), hdr("models where self costs more")],
    [cell("A: lesion, then Indonesian", { bold: true }), cc("4.5 / 1.1"), cc("3.3 / 0.6"), cc("5.3 / 1.6"), cc("13 of 13")],
    [cell("B: lesion, then next language", { bold: true }), cc("not possible"), cc("7.3 / 5.5"), cc("7.3 / 5.6"), cc("9 of 9")],
    [cell("C: lesion, then same language", { bold: true }), cc("12.5 / 11.3"), cc("6.6 / 5.5"), cc("7.1 / 6.0"), cc("13 of 13")],
    [cell("alpha: freeze, then Indonesian", { bold: true }), cc("3.2 / 3.0"), cc("2.9 / 2.9"), cc("2.9 / 3.0"), cc("9 of 13")],
    [cell("beta: freeze, then next language", { bold: true }), cc("not possible"), cc("0.3 / 0.5"), cc("0.9 / 1.0"), cc("0 of 9")],
    [cell("gamma: freeze, then same language", { bold: true }), cc("−0.9 / −0.8"), cc("−0.6 / −0.6"), cc("−0.6 / −0.5"), cc("1 of 13")],
  ], { x: 0.6, y: 1.65, w: 12.1, colW: [3.3, 2.0, 2.5, 2.4, 1.9], rowH: [0.6, 0.48, 0.48, 0.48, 0.48, 0.48, 0.48], ...TB });
  txt(s, "Each cell: extra loss after 1,000 training steps (1,500 for Indonesian), in % of the baseline loss, written self / task. Half of each of the 8 MLP layers; average over all checkpoints from phase 4 on and all models of the set.",
    { x: 0.6, y: 5.3, w: 12.1, h: 0.55, fontSize: 11.5, color: DGREY, italic: true });
  bottom(s, "Lesion: the self costs more in every model in trials A, B and C. Freeze: self and task cost the same, and freezing half a layer costs under 1% on the next language.",
    "The model needs what the self already computes. It does not need to change those neurons to learn something new.");
}
exp("Trial A: after a self lesion, a new language is learned worse",
  "Does the model need the self to learn a language it has never seen?",
  [["WHAT WE DID", "Re-drew the weights of half of each MLP layer: self neurons, or the same number of task neurons. Then trained on Indonesian for 1,500 steps."],
   ["MODELS AND PHASES", "13 pilot models, every checkpoint from phase 4 to 30 (56 to 58 checkpoints per language set). All 8 MLP layers."],
   ["WHAT IS PLOTTED", "Extra loss on held-out Indonesian, in % of the same checkpoint trained the same way with no lesion. Averaged from step 100 on, over checkpoints and models."]],
  "w2_trials",
  "Self 4.5 / 3.3 / 5.3% against task 1.1 / 0.6 / 1.6%. Self costs more in 13 of 13 models.",
  "The self matters for learning something new, in every model. It matters about as much in the Hindi-only model as in the continual ones.");
exp("The cost of a lesion shrinks with more training: it is a delay",
  "If the model trains much longer after the lesion, does the damage go away?",
  [["WHAT WE DID", "Same lesion as Trial A (half of each layer, self or task), but 5,000 training steps on Indonesian instead of 1,500, with the loss measured 12 times along the way."],
   ["MODELS AND PHASES", "Pilot models, 3 checkpoints per model. All 8 MLP layers."],
   ["WHAT IS PLOTTED", "Extra loss in % of the no-lesion model at the same step. Median over checkpoints and models. 0 = as good as no lesion."]],
  "w2_recovery",
  "Self lesion: 4 to 7% extra loss early, 1.0 to 1.7% at step 5,000. Task lesion ends at 0.7 to 1.0%. Self is above task at every step.",
  "The effect is slower recovery, not permanent damage. Both curves are still falling at 5,000 steps.");
exp("Shuffle lesion: the result does not depend on how the lesion is done",
  "Re-drawing weights changes their size. Does the self still cost more if the weight values are kept?",
  [["WHAT WE DID", "Shuffle lesion (Adi's suggestion): each chosen neuron's incoming weights are put in a random order, and so are its outgoing weights. Every weight value is kept, so the statistics do not change."],
   ["MODELS AND PHASES", "The same 13 pilot models and checkpoints as Trial A. Half of each of the 8 MLP layers. Then 1,500 steps on Indonesian."],
   ["WHAT IS PLOTTED", "Extra loss on Indonesian in % of the no-lesion run, averaged from step 100 on, over checkpoints and models."]],
  "w2_shuffle",
  "Self 11.5 / 12.5 / 16.8% against task 5.8 / 7.2 / 10.2%. Self costs more in 13 of 13 models.",
  "Same conclusion with a lesion that keeps the weight statistics. Task neurons are not empty either: shuffling them costs 6 to 10%.");
{
  const s = slide("The robot paper's figure: persistence and sizes over training");
  question(s, "In the paper's own format: do self neurons persist more than task neurons, and how big is each group?");
  img(s, "w2_cycles", 0.6, 1.55, 8.2, 4.35);
  card(s, [["HOW TO READ IT", "Top row: persistence from one checkpoint to the next (1 = unchanged). Bottom row: number of neurons in each group, out of 2,560 per layer."],
    ["LINES", "Dark blue / light blue: self / task in the encoder. Brown / orange: self / task in the decoder. Dashed = average from phase 6 on."],
    ["AVERAGED OVER", "Median over the models of each kind (4, 5, 4). Encoder and decoder = average of their 4 MLP layers."]], 8.95, 1.55, 3.75, 4.35, 11);
  bottom(s, "Self / task persistence: Hindi only 0.95 / 0.93. Related: encoder 0.79 / 0.70, decoder 0.68 / 0.60. Distant: encoder 0.74 / 0.65, decoder 0.43 / 0.37.",
    "Switching languages opens a gap between self and task (0.06 to 0.10). Without switching the gap is 0.02.");
}

// =====================================================================================================  WEEK OF DEC 1
divider("Week of Dec 1", "The big run: 27 models on two ladders of languages",
  "Does the self matter more when the languages are less related? One shared tokenizer, 9 language sets, 3 seeds each, 837 checkpoints.");
SECTION = "Week of Dec 1 · the 27-model relatedness run";
{
  const s = slide("The question, and the nine language sets");
  question(s, "Does the self become more important as the languages of a model get less related?");
  s.addTable([
    [hdr("ladder"), hdr("languages (training order)"), hdr("how different the languages are\n(token distance, 0 to 1)"), hdr("family-tree distance\n(URIEL, 0 to 1)")],
    [cc("Hindi", { bold: true }), cell("Hindi"), cc("one language"), cc("one language")],
    [cc(""), cell("Hindi, Marathi, Nepali (same script)"), cc("0.45"), cc("0.45")],
    [cc(""), cell("Hindi, Gujarati, Punjabi (three scripts)"), cc("0.92"), cc("0.45")],
    [cc(""), cell("Hindi, Chinese, Arabic"), cc("0.93"), cc("1.00")],
    [cc("Spanish", { bold: true }), cell("Spanish"), cc("one language"), cc("one language")],
    [cc(""), cell("Spanish, Portuguese, Italian"), cc("0.43"), cc("0.22")],
    [cc(""), cell("Spanish, French, Romanian"), cc("0.50"), cc("0.34")],
    [cc(""), cell("Spanish, German, Russian"), cc("0.75"), cc("0.85")],
    [cc(""), cell("Spanish, Chinese, Arabic"), cc("0.91"), cc("1.00")],
  ], { x: 0.6, y: 1.6, w: 12.1, colW: [1.4, 4.7, 3.2, 2.8], rowH: [0.6, 0.36, 0.36, 0.36, 0.36, 0.36, 0.36, 0.36, 0.36, 0.36], ...TB });
  txt(s, "Token distance = how different the token frequencies of the set's languages are under our shared tokenizer. URIEL = a published database of distances between languages. Both are averages over the pairs of a set.",
    { x: 0.6, y: 5.55, w: 12.1, h: 0.4, fontSize: 11.5, color: DGREY, italic: true });
  bottom(s, "Each ladder goes from one language, to three close languages, to three unrelated languages. Every set of a ladder starts with the same language.",
    "Two ladders, so a trend has to show up twice to be believed.", 6.05, 0.95);
}
{
  const s = slide("The run in numbers");
  const tiles = [["27", "models trained from scratch", "9 language sets × 3 seeds"], ["837", "checkpoints saved", "31 per model, all checked on Hugging Face"],
    ["30", "phases per model", "= 10 cycles of the three languages"], ["8", "GPUs for 56.5 hours", "about $390 in total"]];
  tiles.forEach(([big, lab, sub], i) => {
    const x = 0.6 + i * 3.075; box(s, x, 1.1, 2.875, 1.75, PALE, LINE);
    txt(s, big, { x, y: 1.18, w: 2.875, h: 0.8, fontFace: H, fontSize: 40, bold: true, color: BLUE, align: "center", valign: "middle" });
    txt(s, lab, { x: x + 0.1, y: 1.98, w: 2.675, h: 0.36, fontSize: 14, bold: true, color: NAVY, align: "center" });
    txt(s, sub, { x: x + 0.1, y: 2.36, w: 2.675, h: 0.4, fontSize: 11.5, color: DGREY, align: "center" });
  });
  s.addTable([
    [hdr("what was the same for every model"), hdr("tests run on the checkpoints"), hdr("problems during the run, and the fix")],
    [cell("One shared tokenizer (32,000 pieces) for all 14 training languages.\n\nSame model, same recipe, up to 1 million sentence pairs per language.\n\n4 new languages kept out of all training: Indonesian, Turkish, Finnish, Korean.", { valign: "top" }),
     cell("Persistence: every phase change, all 8 layers.\n\nLesion, then a new language: 7 checkpoints × 4 new languages per model.\n\nLesion, then the next language, and forgetting of the previous one: 14 checkpoints per model.\n\nSame lesion everywhere: 640 neurons per layer, weights shuffled, self against 640 task neurons.", { valign: "top" }),
     cell("The first Nepali data was too small and mostly software text. Training kept failing. Replaced with about 1 million pairs and re-ran only those 3 models.\n\nThe “lost plasticity” rule stopped the Spanish-only models early (it was overfitting, not plasticity loss). Rule fixed, analysis redone.\n\n40 analysis jobs ran out of GPU memory and were re-run.", { valign: "top" })],
  ], { x: 0.6, y: 3.05, w: 12.1, colW: [3.6, 4.2, 4.3], rowH: [0.38, 2.75], ...TB, fontSize: 11.5 });
  note(s, "Why 8 GPUs: 27 models to train, then several hundred lesion-and-retrain jobs on their checkpoints. Because of cost, training stopped at 30 phases and was not run until loss of plasticity.", 6.4);
}
exp("Result 1: self neurons persist more, and switching widens the gap",
  "Do self neurons stay more stable than task neurons in all 27 models?",
  [["WHAT WE DID", "For every phase change, matched each neuron to itself in the next checkpoint and scored how similar it stayed (activity and connections)."],
   ["MODELS AND PHASES", "All 27 models, all 8 MLP layers, the 24 phase changes after phase 6."],
   ["WHAT IS PLOTTED", "Average persistence of self neurons and of task neurons. 1 = unchanged. Each bar = average over neurons, layers, phase changes and 3 seeds."]],
  "w3_persistence",
  "One language: 0.95 vs 0.93 (gap 0.02). Three languages: gap 0.06 to 0.09 in every set. Self above task in all 27 models.",
  "This is the paper's main finding, repeated in language: switching tasks separates a stable group from the rest.");
exp("Result 2: a self lesion costs about twice as much as a task lesion",
  "After a lesion, how much worse does each model learn a brand-new language?",
  [["WHAT WE DID", "Shuffled the weights of 640 neurons in every MLP layer: self neurons, or 640 task neurons. Then trained 1,500 steps on a new language."],
   ["MODELS AND PHASES", "All 27 models, 7 checkpoints each (every 4th phase), 4 new languages: Indonesian, Turkish, Finnish, Korean. 756 measurements."],
   ["WHAT IS PLOTTED", "Extra loss on the new language in % of the no-lesion run, averaged from step 100 on, over the 4 languages, 7 checkpoints and 3 seeds."],
   ["ALSO IN chrF", "The self lesion lowers chrF by 2.2 points, the task lesion by 1.1."]],
  "w3_lesion",
  "Self costs 1.7 to 2.4 times more than task in every set. In raw loss, self is above task in 756 of 756 measurements.",
  "The self is more important than other neurons for learning something new, in every model and with 3 seeds.");
exp("Result 3: the self does NOT matter more for less related languages",
  "Our hypothesis: the more different the languages, the more the model relies on the self. Is that true?",
  [["WHAT WE DID", "Took the lesion result of the previous slide and divided: cost of a self lesion ÷ cost of a task lesion, for every set."],
   ["HOW TO READ IT", "Across: how different the three languages of the set are. Up: how many times more a self lesion costs. Dashed lines: the one-language model."],
   ["AVERAGED OVER", "4 new languages, 7 checkpoints, 3 seeds per point."],
   ["WHY IT FALLS", "With distant languages ANY lesion costs more, and the cost of task neurons rises faster than the cost of the self."]],
  "w3_distance",
  "The ratio falls with distance in both ladders: 1.84 to 1.66 (Hindi sets), 2.14 to 1.72 (Spanish sets). It is highest with one language: 2.0 and 2.4.",
  "The hypothesis is not supported. Distant languages make the whole network more important, not the self in particular.");
exp("The one measure that does rise with distance: forgetting",
  "After a self lesion, is the PREVIOUS language forgotten more, and does that grow with distance?",
  [["WHAT WE DID", "Lesioned 640 neurons per layer (self or task), trained 1,000 steps on the next language of the set, then measured the loss on the language trained just before."],
   ["MODELS AND PHASES", "The 21 three-language models, 14 checkpoints each."],
   ["WHAT IS PLOTTED", "Extra loss on the previous language: self lesion minus task lesion, in points of % of the no-lesion run. Mean of 3 seeds."],
   ["CAUTION", "We looked at 8 measures against 8 distance measures. One positive trend among many needs new seeds before we rely on it."]],
  "w3_forgetting",
  "Close sets: 0.9 to 1.4 points. Most distant sets: about 3 points. It rises in both ladders.",
  "Losing the self costs more old knowledge when languages are far apart. Promising, not yet solid.");
exp("Check: the models are real translators, and distance causes real forgetting",
  "How well do the models translate, and how much do they forget by the end of training?",
  [["WHAT WE DID", "Measured chrF (translation quality, higher is better) of the first language of a set at two moments."],
   ["THE TWO BARS", "Blue: right after the last phase that trained that language. Grey: at the end of training, when the third language has just been trained."],
   ["MODELS", "27-model run, mean of 3 seeds. FLORES devtest sentences."],
   ["ALL LANGUAGES", "Right after their own phase: Hindi 48 to 52, Spanish 49 to 52, Portuguese and French 63, Arabic 53, Chinese 26 to 27."]],
  "w3_chrf",
  "Hindi falls from 52 to 28 next to Marathi and Nepali, and from 51 to 6 next to Chinese and Arabic. Spanish: 52 to 29, and 52 to 9.",
  "The distance ladders are real: more distant languages interfere far more. Even so, the self does not gain importance (previous slides).");
{
  const s = slide("The big run: what holds and what does not");
  s.addTable([
    [hdr("claim"), hdr("evidence from the 27 models"), hdr("verdict")],
    [cell("A large co-firing group exists in every layer", { bold: true }), cell("46 to 58% of the working neurons, in all 27 models and all 8 layers"), cc("holds", { bold: true, color: RESLINE })],
    [cell("Self neurons persist more than task neurons", { bold: true }), cell("Self above task in all 27 models"), cc("holds", { bold: true, color: RESLINE })],
    [cell("Switching languages widens that gap", { bold: true }), cell("Gap 0.02 with one language, 0.06 to 0.09 with three"), cc("holds", { bold: true, color: RESLINE })],
    [cell("A self lesion costs more than a task lesion", { bold: true }), cell("1.7 to 2.4 times more, in every set; 756 of 756 measurements"), cc("holds", { bold: true, color: RESLINE })],
    [cell("The self matters more for less related languages", { bold: true }), cell("Self ÷ task falls with distance in both ladders"), cc("does not hold", { bold: true, color: "C8102E" })],
    [cell("A self lesion makes the model forget more when languages are distant", { bold: true }), cell("Rises in both ladders, but found among many measures"), cc("promising", { bold: true, color: "9A6B00" })],
  ], { x: 0.6, y: 1.1, w: 12.1, colW: [4.6, 5.6, 1.9], rowH: [0.38, 0.6, 0.6, 0.6, 0.6, 0.6, 0.75], ...TB });
  bottom(s, "Open questions: lesions cost about twice as much in the Hindi ladder as in the Spanish ladder (cause unknown); only 30 phases; Nepali data is noisy.",
    "The existence, persistence and lesion results are solid with 3 seeds. The relatedness hypothesis failed.", 5.75, 1.0);
}

// =====================================================================================================  WEEK OF DEC 8
divider("Week of Dec 8", "Writing the paper, and the checks a reviewer would ask for",
  "A first full draft in ICML format, then five checks on the existing checkpoints: stricter threshold, matched neurons, encoder against decoder, the same neurons over time, and what the neurons respond to.");
SECTION = "Week of Dec 8 · paper draft and reviewer checks";
{
  const s = slide("A full paper draft in ICML 2027 format");
  s.addTable([
    [hdr("item"), hdr("what was done")],
    [cell("The draft", { bold: true }), cell("Written as a conference paper in the official ICML 2027 style: 8 pages of main text, plus references and appendices. Abstract deadline 14 Jan 2027, full paper 22 Jan 2027.")],
    [cell("The word “self”", { bold: true }), cell("Replaced by “core” in the paper (decision from the Nov 11 meeting). “Semantic core” was considered, but our checks do not show that these neurons carry meaning. This deck keeps “self” so that slides stay comparable.")],
    [cell("The robot paper", { bold: true }), cell("The paper no longer leans on it: it is one related study, cited in two sentences.")],
    [cell("Metrics written out", { bold: true }), cell("The self, persistence, and lesion cost are defined with formulas. Seeds, layers, checkpoints, phases and the loss are listed in one table. Each choice is backed by a published method.")],
    [cell("chrF", { bold: true }), cell("Translation quality of every language is in the main table, and the lesion result is confirmed in chrF. Loss stays the main measure because it separates self from task in 756 of 756 measurements, chrF in 711 of 756.")],
    [cell("Review rounds", { bold: true }), cell("The draft went through several rounds of critical review. Each objection that could be answered with existing checkpoints was turned into a check (next slides).")],
  ], { x: 0.6, y: 1.1, w: 12.1, colW: [2.3, 9.8], rowH: [0.38, 0.75, 0.75, 0.5, 0.75, 0.75, 0.6], ...TB });
  note(s, "Cost of the checks on the next slides: about $12 in total (two runs of about 1.5 and 1 hour on 8 rented GPUs). No new models were trained.", 6.3);
}
exp("Check 1: stricter threshold, and matched neurons",
  "Is the lesion effect an artifact of the loose threshold, or of the self simply being the most active neurons?",
  [["WHAT WE DID", "Repeated the new-language lesion test with three groups of the same size: self, random task neurons, and task neurons MATCHED one-to-one to the lesioned self neurons (same average activity, firing rate, activity spread, outgoing weight size)."],
   ["TWO THRESHOLDS", "Left: self found at 0.20. Right: at 0.30, where an untrained model has no big group and the self is 6 to 11% of a layer."],
   ["MODELS AND PHASES", "9 models (seed 1 of each language set), checkpoints after phases 20 and 28, Indonesian and Turkish: 36 measurements. All 8 MLP layers."]],
  "w4_checks",
  "At 0.20: self 6.7%, random 3.9%, matched 4.1% (self highest in 36 of 36). At 0.30: 1.4%, 0.6%, 1.0% (self above random 36 of 36, above matched 31 of 36).",
  "The effect is not made by the loose threshold. Activity explains none of it at 0.20 and about half of it at 0.30. One seed per set so far.");
exp("Check 2: the lesion effect comes mostly from the encoder",
  "Where in the model does the self matter: where it reads English, or where it writes the translation?",
  [["WHAT WE DID", "Lesioned 640 neurons in each of the 4 encoder MLP layers only, or in each of the 4 decoder MLP layers only: self neurons, or random task neurons."],
   ["MODELS AND PHASES", "9 models (seed 1 of each set), checkpoints after phases 20 and 28, then 1,500 steps on Indonesian or Turkish: 36 measurements."],
   ["WHAT IS PLOTTED", "Extra loss on the new language in % of the no-lesion run. Bars = mean of the 36 measurements."],
   ["CAUTION", "A new language favours the encoder by design: the English side transfers, the decoder has to adapt anyway."]],
  "w4_encdec",
  "Encoder: self 5.45% vs random 3.40% (36 of 36). Decoder: 0.82% vs 0.16% (34 of 36). The encoder lesion costs more in 36 of 36.",
  "The self matters most in the part that reads the same English for every language. That is also where the persistence gap is largest.");
exp("Check 3: is the self the same neurons over time?",
  "Is the self the same set of neurons at every checkpoint, or do neurons move in and out?",
  [["WHAT WE DID", "Compared WHICH neurons are in the self at two checkpoints of the same model. Overlap = neurons in both ÷ neurons in either. 1 = identical."],
   ["MODELS AND PHASES", "The 21 three-language models, all 8 MLP layers, checkpoints from phase 6 on."],
   ["HOW TO READ IT", "Three bars: checkpoints 1, 3 and 23 phases apart. Dashed line: the overlap two random groups of the same size would have."],
   ["ALSO", "After 23 phases, 67% of the self's neurons are still in it (52% expected by chance). One-language models: 70%."]],
  "w4_overlap",
  "Overlap 0.62 one phase apart, 0.73 three phases apart (same language again), 0.53 after 23 phases. Chance: 0.37.",
  "The self is a stable majority, not a fixed set. Some neurons leave when another language is trained and come back when the first one returns.");
{
  const s = slide("Check 4: what self neurons respond to");
  question(s, "What is different about what self neurons respond to, compared with task neurons of the same activity level?");
  s.addTable([
    [hdr("what was measured"), hdr("self"), hdr("task"), hdr("self higher in"), hdr("in plain words")],
    [cell("How much of a neuron's activity is explained by WHICH token it sees (encoder, three-language models)", { bold: true }), cc("34%"), cc("27%"), cc("96 to 100% of cases"), cell("Self neurons are somewhat more tied to the exact token.")],
    [cell("Does a decoder neuron respond to the same SENTENCES whatever the target language is (correlation, 0 to 1)", { bold: true }), cc("0.34"), cc("0.33"), cc("18% of cases"), cell("No. The decoder self is not more shared across languages.")],
    [cell("How strongly a decoder neuron's direct push on the output favours one script over the others", { bold: true }), cc("0.33"), cc("0.31"), cc("92% of cases"), cell("If anything, slightly more tied to one language.")],
    [cell("Is a neuron matched to itself between two phases (the matching used for persistence)", { bold: true }), cc("98 to 100%"), cc("99 to 100%"), cc(""), cell("Yes. Neurons keep their identity, so “the same neuron” is meaningful.")],
  ], { x: 0.6, y: 1.65, w: 12.1, colW: [4.5, 0.9, 0.9, 1.7, 4.1], rowH: [0.38, 0.75, 0.75, 0.75, 0.75], ...TB });
  txt(s, "9 models (seed 1 of each language set), phases 12, 20 and 28, FLORES sentences. “Cases” = one model, one phase, one layer; self and task compared inside 10 groups of equal activity. The first three rows are small differences from one seed per set.",
    { x: 0.6, y: 5.2, w: 12.1, h: 0.6, fontSize: 11.5, color: DGREY, italic: true });
  bottom(s, "Self neurons are a little more tied to the current token. In the decoder they are NOT a language-independent backbone.",
    "We now know where the self matters (the encoder) and that it is not a shared store of meaning. What it computes is still open.");
}
{
  const s = slide("Where the project stands, and what is still needed for ICML");
  s.addTable([
    [hdr("#"), hdr("still to do"), hdr("scope"), hdr("why"), hdr("estimated cost")],
    [cc("1"), cell("Multitask baselines", { bold: true }), cell("7 three-language sets × 3 seeds = 21 new models, all languages mixed in every batch, same tokenizer, 30 phases. Then persistence and the new-language lesion test."), cell("“Switching causes the persistence gap” rests on one old multitask model. This is the only major experiment missing."), cc("about $260")],
    [cc("2"), cell("Seeds 2 and 3 for the Dec 8 checks", { bold: true }), cell("18 existing models, no new training."), cell("Checks 1 to 4 use one seed per set."), cc("about $25")],
    [cc("3"), cell("Encoder / decoder lesion on known languages", { bold: true }), cell("9 existing models, forgetting test and no-retraining test."), cell("The new-language test favours the encoder by design."), cc("about $5")],
    [cc("4"), cell("Longer training (optional)", { bold: true }), cell("Extend the 27 models from 30 to 60 phases."), cell("No model lost plasticity in 30 phases."), cc("about $370")],
  ], { x: 0.6, y: 1.1, w: 12.1, colW: [0.5, 2.7, 4.3, 3.3, 1.3], rowH: [0.38, 1.05, 0.55, 0.6, 0.55], ...TB });
  txt(s, "Costs are estimates from the last runs on rented GPUs. Before 14 Jan, without any compute: author list, whether the robot paper can be cited, checking every reference.",
    { x: 0.6, y: 4.5, w: 12.1, h: 0.5, fontSize: 11.5, color: DGREY, italic: true });
  bottom(s, "Solid with 27 models and 3 seeds: the self exists, persists more, and a lesion of it costs about twice as much. Not supported: more importance for less related languages.",
    "The claim that still needs its control is the central one: that SWITCHING, not knowing several languages, opens the gap.", 5.2, 1.2);
}
pres.writeFile({ fileName: "/home/claude/deck/new_slides.pptx" }).then(() => console.log("written"));
