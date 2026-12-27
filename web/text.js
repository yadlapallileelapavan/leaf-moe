// Every word on screen, in both languages. Disease order must match model/info.json.
const TEXT = {
  te: {
    other: "English", navCheck: "చూడండి", navSpeed: "వేగం", navProject: "ప్రాజెక్ట్",
    loading: "మోడల్ లోడ్ అవుతోంది…", take: "ఫోటో తీయండి", pick: "గ్యాలరీ నుంచి",
    tip: "ఒకే టమాటా ఆకు, దగ్గరగా, మంచి వెలుతురులో. ఫోటో మధ్య భాగాన్ని చూస్తుంది.",
    samples: "నమూనా ఆకులు", sampleTag: "నమూనా ఫోటో", how: "ఎలా నిర్ణయించింది?",
    viewPhoto: "ఫోటో", viewCam: "కారణం", viewAttention: "దృష్టి", viewExperts: "నిపుణులు",
    notePhoto: "మోడల్ చూసిన ఫోటో ఇదే. ఎక్కడ చూసిందో తెలుసుకోవడానికి “దృష్టి” నొక్కండి.",
    noteCam: (d) => `“${d}” వైపు మొగ్గు చూపిన భాగాలు వెలుగులో ఉన్నాయి. ఇది “దృష్టి” కంటే ముతకగా ఉంటుంది. (Grad-CAM)`,
    noteAttention: "మోడల్ ఎక్కువగా చూసిన చోట భూతద్దం ఉంది. చీకటి భాగాలను తక్కువ చూసింది. (Attention rollout)",
    noteExperts: "ఫోటోలో 144 ముక్కలు ఉంటాయి. ప్రతి ముక్కను నలుగురు నిపుణుల్లో ఒక్కరే చూస్తారు. ఒక ముక్కను తాకండి.",
    layer: "పొర", cell: (e, p) => `ఈ ముక్కను నిపుణుడు ${e} చూశారు (${p}%).`,
    sure: (p) => `${p}% నమ్మకం`, unsureTitle: "ఖచ్చితంగా చెప్పలేను",
    unsure: "ఫోటో స్పష్టంగా లేదు, లేదా ఇది టమాటా ఆకు కాకపోవచ్చు. ఒక్క ఆకును దగ్గరగా మళ్లీ ఫోటో తీయండి.",
    noLeafTitle: "ఆకు కనిపించలేదు", noLeaf: "ఫోటో మధ్యలో ఆకు ఉండేలా, దగ్గరగా మళ్లీ తీయండి.",
    maybe: "దగ్గరగా ఉన్నవి", signs: "లక్షణాలు", todo: "ఏం చేయాలి",
    officer: "మందు వాడే ముందు మీ వ్యవసాయ అధికారిని అడగండి.",
    here: (ms) => `ఈ పరికరంలోనే ${ms} ms లో లెక్కించింది. ఫోటో ఎక్కడికీ పంపలేదు.`,
    badPhoto: "ఈ ఫోటో తెరవలేకపోయాను. JPG లేదా PNG ఫోటో ఎంచుకోండి.",
    failed: "మోడల్ లోడ్ కాలేదు. ఇంటర్నెట్ ఉన్నప్పుడు పేజీని మళ్లీ తెరవండి.",
    truth: (d) => `ఈ నమూనా ఫోటో అసలు పేరు: ${d}`,
    speedTitle: "ఈ పరికరంలో వేగం", speedIntro: "మూడు మోడళ్లు ఇదే పరికరంలో ఒక్కొక్కటి 100 సార్లు నడుస్తాయి. సుమారు అర నిమిషం పడుతుంది.",
    speedRun: "కొలవడం మొదలుపెట్టండి", speedBusy: (n) => `${n} నడుస్తోంది…`, speedDone: "పూర్తయింది", speedCopy: "ఫలితాలు కాపీ చేయండి", copied: "కాపీ అయింది",
    model: "మోడల్", typical: "మధ్య సమయం", slow: "95% లోపు", file: "ఫైల్",
    names: { student: "చిన్న మోడల్ (ఒక నిపుణుడు)", dense: "నిపుణులు లేని చిన్న మోడల్", teacher: "పెద్ద మోడల్ (టీచర్)" },
    projectTitle: "ప్రాజెక్ట్ గురించి",
  },
  en: {
    other: "తెలుగు", navCheck: "Check", navSpeed: "Speed", navProject: "Project",
    loading: "Loading the model…", take: "Take a photo", pick: "From gallery",
    tip: "One tomato leaf, close up, in good light. The middle of the photo is used.",
    samples: "Sample leaves", sampleTag: "Sample photo", how: "How it decided",
    viewPhoto: "Photo", viewCam: "Reason", viewAttention: "Attention", viewExperts: "Experts",
    notePhoto: "This is the photo the model saw. Tap Attention to see where it looked.",
    noteCam: (d) => `The lit parts pushed the answer towards “${d}”. This map is rougher than Attention. (Grad-CAM)`,
    noteAttention: "The lens is on the spot the model looked at most. Darker parts counted less. (Attention rollout)",
    noteExperts: "The photo is cut into 144 patches. Only one of four experts looks at each patch. Tap a patch.",
    layer: "Layer", cell: (e, p) => `Expert ${e} handled this patch (${p}%).`,
    sure: (p) => `${p}% confident`, unsureTitle: "I cannot say for sure",
    unsure: "The photo may be unclear, or this may not be a tomato leaf. Take another photo of one leaf, close up.",
    noLeafTitle: "No leaf found", noLeaf: "Take the photo again, close up, with the leaf in the middle.",
    maybe: "Closest matches", signs: "Signs", todo: "What to do",
    officer: "Ask your agriculture officer before using any chemical.",
    here: (ms) => `Worked out on this device in ${ms} ms. The photo was not sent anywhere.`,
    badPhoto: "This photo could not be opened. Choose a JPG or PNG photo.",
    failed: "The model did not load. Open the page again when you have internet.",
    truth: (d) => `Correct answer for this sample: ${d}`,
    speedTitle: "Speed on this device", speedIntro: "Three models each run 100 times on this device. It takes about half a minute.",
    speedRun: "Start measuring", speedBusy: (n) => `Running: ${n}`, speedDone: "Finished", speedCopy: "Copy the results", copied: "Copied",
    model: "Model", typical: "Typical", slow: "95% within", file: "File",
    names: { student: "Sparse student (one expert)", dense: "Small model without experts", teacher: "Large teacher" },
    projectTitle: "About the project",
  },
};

// Name, signs, what to do step by step, and a note that comes before the steps.
const DISEASES = [
  { en: ["Bacterial spot", "Small dark, wet-looking spots that turn brown, often with a yellow edge.", ["Remove badly spotted leaves", "Do not water from above", "Stay out of the plants while they are wet"]],
    te: ["బ్యాక్టీరియా మచ్చ", "చిన్న, తడిగా కనిపించే నల్లటి మచ్చలు. తర్వాత గోధుమ రంగుకు మారి, చుట్టూ పసుపు అంచు వస్తుంది.", ["ఎక్కువ మచ్చలున్న ఆకులు తీసేయండి", "పై నుంచి నీళ్లు పోయకండి", "మొక్కలు తడిగా ఉన్నప్పుడు తాకకండి"]] },
  { en: ["Early blight", "Brown spots with rings like a target, on the older, lower leaves first.", ["Remove the affected lower leaves", "Cover the soil with mulch", "Keep the leaves dry"]],
    te: ["ఎర్లీ బ్లైట్", "గుండ్రని వలయాలున్న గోధుమ మచ్చలు. ముందు కింది పాత ఆకులపై వస్తాయి.", ["మచ్చలున్న కింది ఆకులు తీసేయండి", "నేలపై గడ్డి పరచండి", "ఆకులు తడవకుండా చూడండి"]] },
  { en: ["Late blight", "Large dark, greasy patches. It spreads fast in cool, wet weather.", ["Remove the affected plants today", "Keep them away from the others"]],
    te: ["లేట్ బ్లైట్", "పెద్ద, నల్లటి, జిడ్డుగా కనిపించే మచ్చలు. చల్లని తడి వాతావరణంలో వేగంగా వ్యాపిస్తుంది.", ["సోకిన మొక్కలను ఈ రోజే తీసేయండి", "వాటిని మిగతా మొక్కలకు దూరంగా ఉంచండి"]] },
  { en: ["Leaf mould", "Pale yellow patches on top, with olive-coloured mould underneath.", ["Space the plants out to give them more air", "Remove crowded leaves"]],
    te: ["ఆకు బూజు", "ఆకు పైన లేత పసుపు మచ్చలు, అడుగున ఆలివ్ రంగు బూజు.", ["మొక్కలకు గాలి తగిలేలా చూడండి", "దగ్గరగా ఉన్న ఆకులు తీసేయండి"]] },
  { en: ["Septoria leaf spot", "Many small round spots with a grey middle and a dark edge.", ["Remove the spotted lower leaves", "Stop soil from splashing onto the plant"]],
    te: ["సెప్టోరియా ఆకుమచ్చ", "బూడిద రంగు మధ్య, ముదురు అంచు ఉన్న చాలా చిన్న గుండ్రని మచ్చలు.", ["మచ్చలున్న కింది ఆకులు తీసేయండి", "మట్టి చింది ఆకులపై పడకుండా చూడండి"]] },
  { en: ["Spider mites", "Tiny pale dots, and fine webs under the leaf.", ["Look under the leaves", "Wash the mites off with a strong spray of water"]],
    te: ["ఎర్ర నల్లి", "చిన్న లేత చుక్కలు, ఆకు అడుగున సన్నని గూడు.", ["ఆకుల అడుగున చూడండి", "నీటిని బలంగా చల్లి నల్లిని కడిగేయండి"]] },
  { en: ["Target spot", "Brown spots with a light middle and faint rings.", ["Remove the spotted leaves", "Let more air through the plants"]],
    te: ["టార్గెట్ స్పాట్", "మధ్యలో లేత రంగు, సన్నని వలయాలున్న గోధుమ మచ్చలు.", ["మచ్చలున్న ఆకులు తీసేయండి", "మొక్కల మధ్య గాలి ఆడేలా చూడండి"]] },
  { en: ["Yellow leaf curl virus", "Small leaves that curl upward and turn yellow at the edges.", ["Remove the plant", "Control the whiteflies that carry the virus"], "There is no cure."],
    te: ["పసుపు ఆకుముడత వైరస్", "ఆకులు చిన్నగా, పైకి ముడుచుకుని, అంచులు పసుపుగా మారతాయి.", ["మొక్కను తీసేయండి", "వైరస్‌ను మోసే తెల్లదోమను అదుపు చేయండి"], "దీనికి మందు లేదు."] },
  { en: ["Mosaic virus", "Light and dark green patches mixed together, sometimes with narrow leaves.", ["Remove the plant", "Then wash your hands and tools"], "There is no cure."],
    te: ["మొజాయిక్ వైరస్", "లేత, ముదురు ఆకుపచ్చ మచ్చలు కలిసి ఉంటాయి. కొన్నిసార్లు ఆకులు సన్నగా ఉంటాయి.", ["మొక్కను తీసేయండి", "తర్వాత చేతులు, పనిముట్లు కడగండి"], "దీనికి మందు లేదు."] },
  { en: ["Healthy leaf", "None of the nine diseases was found on this leaf.", ["Check a few leaves again next week, including the undersides"]],
    te: ["ఆరోగ్యంగా ఉంది", "ఈ ఆకుపై తొమ్మిది తెగుళ్లలో ఏదీ కనిపించలేదు.", ["వచ్చే వారం మరికొన్ని ఆకులు, వాటి అడుగు భాగం కూడా చూడండి"]] },
];

// The Project page. Every number comes from model/results.json and model/info.json.
const RUN_NAMES = {
  teacher: ["పెద్ద మోడల్ (టీచర్)", "Large teacher, all experts on"],
  dense_small: ["నిపుణులు లేని మోడల్, అదే పని", "No experts, same work"],
  dense_large: ["నిపుణులు లేని మోడల్, అదే సైజు", "No experts, same size"],
  moe: ["ఒక నిపుణుడు, లేబుల్స్ మాత్రమే", "One expert on, labels only"],
  moe_kd: ["ఒక నిపుణుడు, టీచర్ సమాధానాలతో", "One expert on, copies answers"],
  moe_full: ["ఒక నిపుణుడు, సమాధానాలు + దారి", "One expert on, copies answers and routing"],
  few_moe: ["10% లేబుల్స్, టీచర్ లేకుండా", "10% of labels, no teacher"],
  few_moe_full: ["10% లేబుల్స్, టీచర్‌తో", "10% of labels, with the teacher"],
};
const projectTable = (r, info, k, heads) => {
  const p = (v) => `${(100 * v.mean).toFixed(1)}%`;
  const rows = Object.keys(RUN_NAMES).filter((n) => r.models[n]).map((n) => {
    const m = r.models[n];
    return `<tr class="${info.model.replace(/_\d+$/, "") === n ? "ours" : ""}"><td>${RUN_NAMES[n][k]}</td><td class="n">${p(m.acc)}</td><td class="n">${p(m.acc_new_background)}</td><td class="n">${(m.macs / 1e6).toFixed(0)}</td></tr>`;
  });
  return `<div class="scroll"><table><thead><tr>${heads.map((h, i) => `<th class="${i ? "n" : ""}">${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
};
const pc = (v) => Math.round(100 * v);
/** Accuracy with and without the teacher, as bars that start at zero. */
const gain = (r, few, all, without, with_) => {
  const row = (n, name, own) => { const v = r.models[n].acc.mean; return `<div class="row${own ? " with" : ""}"><span>${name}</span><span class="track"><i style="--v:${v.toFixed(4)}"></i><b>${(100 * v).toFixed(1)}%</b></span></div>`; };
  return `<div class="gain"><div><h3>${few}</h3>${row("few_moe", without)}${row("few_moe_full", with_, true)}</div><div><h3>${all}</h3>${row("moe", without)}${row("moe_full", with_, true)}</div></div>`;
};
const PROJECT = {
  te: (r, i) => `
<p>టమాటా ఆకు ఫోటోను ఫోన్‌లోనే పరీక్షించే చిన్న మోడల్ ఇది. పెద్ద “టీచర్” మోడల్ నుంచి నేర్చుకుంది.</p>
<h2>ఎలా పని చేస్తుంది</h2>
<p>ఫోటోను 144 ముక్కలు చేస్తుంది. ప్రతి ముక్కను నలుగురు నిపుణుల్లో ఒక్కరికే పంపుతుంది. మిగతా ముగ్గురు పని చేయరు, అందుకే పని తగ్గుతుంది. దీన్ని Mixture of Experts అంటారు.</p>
<p>శిక్షణలో టీచర్ రెండు విషయాలు నేర్పుతుంది: సమాధానం ఏమిటి, ఏ ముక్కను ఏ నిపుణుడికి పంపాలి. దీన్ని knowledge distillation అంటారు.</p>
<h2>ఫలితాలు</h2>
<p>శిక్షణలో లేని ${r.sizes.test} ఫోటోలపై కొలిచాం. ఒకే ఆకువి అని తెలిసిన, లేదా అనిపించిన ఫోటోలను శిక్షణకు, పరీక్షకు విడదీయలేదు.</p>
${gain(r, "10% ఫోటోలకే పేర్లు తెలిసినప్పుడు", "అన్ని ఫోటోల పేర్లు తెలిసినప్పుడు", "టీచర్ లేకుండా", "టీచర్‌తో")}
<p>టీచర్ సాయం పేర్లు తక్కువగా ఉన్నప్పుడే ఎక్కువ. కానీ టీచర్ మాత్రం అన్ని పేర్లతో నేర్చుకుంది. చిన్న మోడళ్లవి మూడు శిక్షణల సగటు.</p>
<h2>అన్ని మోడళ్లు</h2>
${projectTable(r, i, 0, ["మోడల్", "సరైనవి", "కొత్త నేపథ్యం", "పని (మిలియన్)"])}
<p>“కొత్త నేపథ్యం” అంటే ఆకు వెనుక భాగాన్ని వేరే ఫోటోతో మార్చి చేసిన పరీక్ష.</p>
<h2>కారణం నమ్మదగినదేనా?</h2>
<p>ఆకు ఫోటోలో ${pc(r.explain.leaf_area)}% ఉంటుంది. “దృష్టి” బరువులో ${pc(r.explain.attention_on_leaf)}% ఆకుపైనే ఉంది. Grad-CAM బరువులో ${pc(r.explain.cam_on_leaf)}% మాత్రమే ఆకుపై ఉంది, అంటే అది ఆకును, నేపథ్యాన్ని బాగా వేరు చేయలేదు.</p>
<p>ముఖ్యమైన 20% భాగాలను మసకబారిస్తే నమ్మకం ఇలా తగ్గింది: “దృష్టి” చూపినవి ${pc(r.explain.fall_attention)} పాయింట్లు, Grad-CAM చూపినవి ${pc(r.explain.fall_cam)}, ఏవో 20% భాగాలు ${pc(r.explain.fall_random)}. అందుకే యాప్ ముందుగా “దృష్టి” చూపిస్తుంది.</p>
<h2>పరిమితులు</h2>
<p>శిక్షణ ఫోటోలు ల్యాబ్‌లో తీసినవి. పొలంలో తీసిన ఫోటోలపై తప్పులు ఎక్కువ ఉండవచ్చు. టమాటా కాని ఆకుకు, ఆకు లేని ఫోటోకు కూడా తెగులు పేరు చెప్పవచ్చు. ఇది వ్యవసాయ అధికారి సలహాకు ప్రత్యామ్నాయం కాదు.</p>
<h2>వివరాలు</h2>
<p>యడ్లపల్లి లీలాపవన్, 23ME1A42D1, రామచంద్ర కాలేజ్ ఆఫ్ ఇంజనీరింగ్. ప్రాజెక్ట్ 58.</p>
<p>ఫోటోలు: PlantVillage, Hughes and Salathé (2015), Mohanty et al. (2016), CC BY-SA 3.0.</p>`,
  en: (r, i) => `
<p>A small model that checks a tomato leaf photo on the phone itself. It learned from a larger “teacher” model.</p>
<h2>How it works</h2>
<p>The photo is cut into 144 patches. Each patch goes to only one of four experts. The other three do nothing for it, which saves work. This is a Mixture of Experts.</p>
<p>During training the teacher passes on two things: what the answer is, and which expert should handle each patch. This is knowledge distillation.</p>
<h2>Results</h2>
<p>Measured on ${r.sizes.test} photos that were not used in training. Photos known or likely to show the same leaf were kept on one side of the split.</p>
${gain(r, "Only 10% of photos labelled", "All photos labelled", "No teacher", "With teacher")}
<p>The teacher helps most when few photos are labelled. The teacher itself learned from all the labels. Small models are averages of three training runs.</p>
<h2>All models</h2>
${projectTable(r, i, 1, ["Model", "Correct", "New background", "Work (million)"])}
<p>“New background” is a test where everything behind the leaf was replaced with another photo.</p>
<h2>Can the reason be trusted?</h2>
<p>The leaf covers ${pc(r.explain.leaf_area)}% of the photo. ${pc(r.explain.attention_on_leaf)}% of the attention falls on it. For Grad-CAM the figure is ${pc(r.explain.cam_on_leaf)}%, so that map does not separate leaf from background well.</p>
<p>Blurring the 20% of patches marked most important lowered the confidence by ${pc(r.explain.fall_attention)} points for attention and ${pc(r.explain.fall_cam)} for Grad-CAM. Blurring a random 20% lowered it by ${pc(r.explain.fall_random)}. That is why the app shows attention first.</p>
<h2>Limits</h2>
<p>The training photos were taken in a lab. Expect more mistakes on photos from a field. The app can also give a disease name to a leaf that is not tomato, or to a photo with no leaf in it. It does not replace an agriculture officer.</p>
<h2>Details</h2>
<p>Yadlapallii Leelapavan, 23ME1A42D1, Ramachandra College of Engineering. Project 58.</p>
<p>Photos: PlantVillage, Hughes and Salathé (2015), Mohanty et al. (2016), CC BY-SA 3.0.</p>`,
};
