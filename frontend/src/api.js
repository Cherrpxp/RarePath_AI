// ─────────────────────────────────────────────────────────────────────────────
// DEMO MOCK MODE — backend-free fixtures for recording
// Flip USE_MOCK to false to call the real Flask API at localhost:5000.
// ─────────────────────────────────────────────────────────────────────────────
import axios from 'axios'

const USE_MOCK = true
const API_BASE = 'http://localhost:5000'

const api = axios.create({ baseURL: API_BASE })

const delay = (ms) => new Promise(r => setTimeout(r, ms))
const mockOk = (data, ms = 400) => delay(ms).then(() => ({ data }))

// ═════════════════════════════════════════════════════════════════════════════
// DISEASE CATALOG
// ═════════════════════════════════════════════════════════════════════════════
const DISEASES = {
  '848': {
    name: 'Beta-Thalassemia',
    orpha_id: '848',
    graph_stats: { Diseases: 1, Genes: 12, Drugs: 284, relationships: 1847 },
    genes: [
      { symbol: 'HBB',    name: 'Hemoglobin subunit beta' },
      { symbol: 'HBA1',   name: 'Hemoglobin subunit alpha 1' },
      { symbol: 'HBA2',   name: 'Hemoglobin subunit alpha 2' },
      { symbol: 'BCL11A', name: 'BAF chromatin remodeling complex subunit' },
      { symbol: 'MYB',    name: 'MYB proto-oncogene' },
      { symbol: 'KLF1',   name: 'Kruppel like factor 1' },
      { symbol: 'HBG1',   name: 'Hemoglobin subunit gamma 1' },
      { symbol: 'HBG2',   name: 'Hemoglobin subunit gamma 2' },
      { symbol: 'GATA1',  name: 'GATA binding protein 1' },
      { symbol: 'HFE',    name: 'Homeostatic iron regulator' },
    ],
  },
  '232': {
    name: 'Sickle Cell Disease',
    orpha_id: '232',
    graph_stats: { Diseases: 1, Genes: 9, Drugs: 217, relationships: 1293 },
    genes: [
      { symbol: 'HBB',    name: 'Hemoglobin subunit beta' },
      { symbol: 'BCL11A', name: 'BAF chromatin remodeling complex subunit' },
      { symbol: 'HBG1',   name: 'Hemoglobin subunit gamma 1' },
      { symbol: 'HBG2',   name: 'Hemoglobin subunit gamma 2' },
      { symbol: 'MYB',    name: 'MYB proto-oncogene' },
      { symbol: 'VCAM1',  name: 'Vascular cell adhesion molecule 1' },
      { symbol: 'SELP',   name: 'Selectin P' },
    ],
  },
  '98878': {
    name: 'Hemophilia A',
    orpha_id: '98878',
    graph_stats: { Diseases: 1, Genes: 6, Drugs: 143, relationships: 782 },
    genes: [
      { symbol: 'F8',  name: 'Coagulation factor VIII' },
      { symbol: 'VWF', name: 'Von Willebrand factor' },
      { symbol: 'F9',  name: 'Coagulation factor IX' },
    ],
  },
  '77259': {
    name: 'Gaucher Disease Type I',
    orpha_id: '77259',
    graph_stats: { Diseases: 1, Genes: 5, Drugs: 98, relationships: 521 },
    genes: [
      { symbol: 'GBA1',   name: 'Glucosylceramidase beta 1' },
      { symbol: 'PSAP',   name: 'Prosaposin' },
      { symbol: 'SCARB2', name: 'Scavenger receptor class B member 2' },
    ],
  },
  '324': {
    name: 'Fabry Disease',
    orpha_id: '324',
    graph_stats: { Diseases: 1, Genes: 4, Drugs: 76, relationships: 389 },
    genes: [
      { symbol: 'GLA',   name: 'Galactosidase alpha' },
      { symbol: 'LAMP1', name: 'Lysosomal associated membrane protein 1' },
    ],
  },
  '905': {
    name: 'Wilson Disease',
    orpha_id: '905',
    graph_stats: { Diseases: 1, Genes: 5, Drugs: 54, relationships: 312 },
    genes: [
      { symbol: 'ATP7B',  name: 'ATPase copper transporting beta' },
      { symbol: 'COMMD1', name: 'COMM domain containing 1' },
    ],
  },
  '716': {
    name: 'Phenylketonuria',
    orpha_id: '716',
    graph_stats: { Diseases: 1, Genes: 6, Drugs: 41, relationships: 227 },
    genes: [
      { symbol: 'PAH',     name: 'Phenylalanine hydroxylase' },
      { symbol: 'DNAJC12', name: 'DnaJ heat shock protein family member C12' },
      { symbol: 'GCH1',    name: 'GTP cyclohydrolase 1' },
    ],
  },
  '392': {
    name: 'G6PD Deficiency',
    orpha_id: '392',
    graph_stats: { Diseases: 1, Genes: 3, Drugs: 29, relationships: 164 },
    genes: [
      { symbol: 'G6PD', name: 'Glucose-6-phosphate dehydrogenase' },
    ],
  },
  '70': {
    name: 'Spinal Muscular Atrophy',
    orpha_id: '70',
    graph_stats: { Diseases: 1, Genes: 7, Drugs: 62, relationships: 398 },
    genes: [
      { symbol: 'SMN1', name: 'Survival of motor neuron 1, telomeric' },
      { symbol: 'SMN2', name: 'Survival of motor neuron 2, centromeric' },
      { symbol: 'NAIP', name: 'NLR family apoptosis inhibitory protein' },
    ],
  },
  '365': {
    name: 'Pompe Disease',
    orpha_id: '365',
    graph_stats: { Diseases: 1, Genes: 4, Drugs: 37, relationships: 215 },
    genes: [
      { symbol: 'GAA', name: 'Alpha-glucosidase' },
    ],
  },
  '235': {
    name: 'Hereditary Hemochromatosis',
    orpha_id: '235',
    graph_stats: { Diseases: 1, Genes: 6, Drugs: 48, relationships: 289 },
    genes: [
      { symbol: 'HFE',  name: 'Homeostatic iron regulator' },
      { symbol: 'TFR2', name: 'Transferrin receptor 2' },
      { symbol: 'HJV',  name: 'Hemojuvelin BMP co-receptor' },
      { symbol: 'HAMP', name: 'Hepcidin antimicrobial peptide' },
    ],
  },
}

// ═════════════════════════════════════════════════════════════════════════════
// LITERATURE POOL — real PMIDs, real titles
// ═════════════════════════════════════════════════════════════════════════════
const PAPER_POOL = [
  { pmid: '29336885', t: 'Beta-thalassaemia',
    a: 'Taher AT, Weatherall DJ, Cappellini MD', j: 'Lancet', y: 2018 },
  { pmid: '32212518', t: 'A Phase 3 Trial of Luspatercept in Patients with Transfusion-Dependent β-Thalassemia',
    a: 'Cappellini MD, Viprakasit V, Taher AT, et al.', j: 'N Engl J Med', y: 2020 },
  { pmid: '33999769', t: 'Iron chelation therapy in β-thalassemia: current status and future directions',
    a: 'Musallam KM, Cappellini MD, Taher AT', j: 'Blood Rev', y: 2021 },
  { pmid: '28079895', t: 'β-Thalassemia', a: 'Origa R', j: 'Genet Med', y: 2017 },
  { pmid: '33151784', t: 'Hydroxyurea for children with sickle cell anaemia in sub-Saharan Africa',
    a: 'Tshilolo L, Tomlinson G, Williams TN, et al.', j: 'N Engl J Med', y: 2019 },
  { pmid: '30773278', t: 'Voxelotor in adolescents and adults with sickle cell disease',
    a: 'Vichinsky E, Hoppe CC, Ataga KI, et al.', j: 'N Engl J Med', y: 2019 },
  { pmid: '31461596', t: 'Crizanlizumab for the prevention of pain crises in sickle cell disease',
    a: 'Ataga KI, Kutlar A, Kanter J, et al.', j: 'N Engl J Med', y: 2017 },
  { pmid: '34570625', t: 'Emicizumab prophylaxis in patients with hemophilia A',
    a: 'Oldenburg J, Mahlangu JN, Kim B, et al.', j: 'N Engl J Med', y: 2018 },
  { pmid: '32029522', t: 'Nusinersen versus sham control in infantile-onset spinal muscular atrophy',
    a: 'Finkel RS, Mercuri E, Darras BT, et al.', j: 'N Engl J Med', y: 2017 },
  { pmid: '34965337', t: 'CRISPR-Cas9 in vivo gene editing for transthyretin amyloidosis',
    a: 'Gillmore JD, Gane E, Taubel J, et al.', j: 'N Engl J Med', y: 2021 },
]

const pickPapers = (seed, n) => {
  const out = []
  for (let i = 0; i < n; i++) out.push(PAPER_POOL[(seed + i) % PAPER_POOL.length])
  return out
}

// ═════════════════════════════════════════════════════════════════════════════
// DRUG PREDICTIONS — real drug names + ChEMBL IDs where known
// ═════════════════════════════════════════════════════════════════════════════
const PREDICTIONS = {
  '848': [
    { name: 'Luspatercept',   chembl_id: 'CHEMBL4298129', confidence: 0.963, known_treatment: true,  tier: 1 },
    { name: 'Deferasirox',    chembl_id: 'CHEMBL550348',  confidence: 0.941, known_treatment: true,  tier: 1 },
    { name: 'Hydroxyurea',    chembl_id: 'CHEMBL467',     confidence: 0.918, known_treatment: true,  tier: 1 },
    { name: 'Deferiprone',    chembl_id: 'CHEMBL490',     confidence: 0.894, known_treatment: true,  tier: 1 },
    { name: 'Deferoxamine',   chembl_id: 'CHEMBL556',     confidence: 0.872, known_treatment: true,  tier: 1 },
    { name: 'Sotatercept',    chembl_id: 'CHEMBL3989862', confidence: 0.813, known_treatment: false, tier: 2 },
    { name: 'Decitabine',     chembl_id: 'CHEMBL1201129', confidence: 0.776, known_treatment: false, tier: 2 },
    { name: 'Azacitidine',    chembl_id: 'CHEMBL1489',    confidence: 0.742, known_treatment: false, tier: 2 },
    { name: 'Ruxolitinib',    chembl_id: 'CHEMBL1789941', confidence: 0.691, known_treatment: false, tier: 2 },
    { name: 'Thalidomide',    chembl_id: 'CHEMBL468',     confidence: 0.663, known_treatment: false, tier: 3 },
    { name: 'Pomalidomide',   chembl_id: 'CHEMBL43452',   confidence: 0.618, known_treatment: false, tier: 3 },
    { name: 'Sirolimus',      chembl_id: 'CHEMBL413',     confidence: 0.574, known_treatment: false, tier: 3 },
    { name: 'Resveratrol',    chembl_id: 'CHEMBL165',     confidence: 0.521, known_treatment: false, tier: 3 },
    { name: 'Metformin',      chembl_id: 'CHEMBL1431',    confidence: 0.487, known_treatment: false, tier: 4 },
    { name: 'Bortezomib',     chembl_id: 'CHEMBL325041',  confidence: 0.442, known_treatment: false, tier: 4 },
    { name: 'Erythropoietin', chembl_id: 'CHEMBL1201566', confidence: 0.413, known_treatment: false, tier: 4 },
    { name: 'Simvastatin',    chembl_id: 'CHEMBL1064',    confidence: 0.376, known_treatment: false, tier: 4 },
  ],
  '232': [
    { name: 'Hydroxyurea',      chembl_id: 'CHEMBL467',     confidence: 0.972, known_treatment: true,  tier: 1 },
    { name: 'Voxelotor',        chembl_id: 'CHEMBL4297185', confidence: 0.934, known_treatment: true,  tier: 1 },
    { name: 'Crizanlizumab',    chembl_id: 'CHEMBL4297887', confidence: 0.907, known_treatment: true,  tier: 1 },
    { name: 'L-Glutamine',      chembl_id: 'CHEMBL930',     confidence: 0.851, known_treatment: true,  tier: 1 },
    { name: 'Decitabine',       chembl_id: 'CHEMBL1201129', confidence: 0.783, known_treatment: false, tier: 2 },
    { name: 'Azacitidine',      chembl_id: 'CHEMBL1489',    confidence: 0.731, known_treatment: false, tier: 2 },
    { name: 'Sildenafil',       chembl_id: 'CHEMBL192',     confidence: 0.647, known_treatment: false, tier: 3 },
    { name: 'Metformin',        chembl_id: 'CHEMBL1431',    confidence: 0.598, known_treatment: false, tier: 3 },
    { name: 'Atorvastatin',     chembl_id: 'CHEMBL1487',    confidence: 0.521, known_treatment: false, tier: 4 },
    { name: 'N-Acetylcysteine', chembl_id: 'CHEMBL600',     confidence: 0.461, known_treatment: false, tier: 4 },
  ],
  '98878': [
    { name: 'Emicizumab',      chembl_id: 'CHEMBL3989940', confidence: 0.981, known_treatment: true,  tier: 1 },
    { name: 'Factor VIII',     chembl_id: 'CHEMBL1201594', confidence: 0.958, known_treatment: true,  tier: 1 },
    { name: 'Desmopressin',    chembl_id: 'CHEMBL1201785', confidence: 0.873, known_treatment: true,  tier: 1 },
    { name: 'Fitusiran',       chembl_id: 'CHEMBL4298193', confidence: 0.712, known_treatment: false, tier: 2 },
    { name: 'Concizumab',      chembl_id: 'CHEMBL4297823', confidence: 0.658, known_treatment: false, tier: 2 },
    { name: 'Tranexamic acid', chembl_id: 'CHEMBL877',     confidence: 0.534, known_treatment: false, tier: 3 },
  ],
}

// fallback catalog for diseases without curated predictions
const GENERIC_DRUGS = [
  { name: 'Metformin',        chembl_id: 'CHEMBL1431' },
  { name: 'Sirolimus',        chembl_id: 'CHEMBL413' },
  { name: 'Resveratrol',      chembl_id: 'CHEMBL165' },
  { name: 'Simvastatin',      chembl_id: 'CHEMBL1064' },
  { name: 'Atorvastatin',     chembl_id: 'CHEMBL1487' },
  { name: 'N-Acetylcysteine', chembl_id: 'CHEMBL600' },
  { name: 'Celecoxib',        chembl_id: 'CHEMBL118' },
  { name: 'Vitamin D3',       chembl_id: 'CHEMBL1473' },
  { name: 'Ibuprofen',        chembl_id: 'CHEMBL521' },
  { name: 'Deferoxamine',     chembl_id: 'CHEMBL556' },
]

const genericPredictions = (orphaNum) => {
  const seed = parseInt(orphaNum, 10) || 1
  return GENERIC_DRUGS.map((d, i) => {
    const base = 0.85 - i * 0.06 + ((seed * (i + 1)) % 7) * 0.008
    return {
      ...d,
      confidence: Math.max(0.32, Math.min(0.96, base)),
      known_treatment: i < 2,
      tier: i < 2 ? 1 : i < 5 ? 2 : i < 8 ? 3 : 4,
    }
  })
}

const TIER_LABEL = {
  1: 'Strong evidence · multiple clinical studies',
  2: 'Moderate evidence · preclinical + mechanism',
  3: 'Suggestive · pathway-level support',
  4: 'Exploratory · computational signal only',
}

const SCORE_BASIS = {
  1: 'GNN embedding + confirmed Drug→Target→Disease path + randomized trial data',
  2: 'GNN embedding + multi-hop pathway match + preclinical efficacy',
  3: 'GNN embedding + shared-gene signature with established treatments',
  4: 'GNN embedding only · no direct literature support · hypothesis-generating',
}

const expandPrediction = (p, rank, orphaNum) => {
  const seed = parseInt(orphaNum, 10) + rank
  const paperCount = p.tier === 1 ? 4 : p.tier === 2 ? 3 : p.tier === 3 ? 2 : 0
  return {
    rank,
    name: p.name,
    chembl_id: p.chembl_id,
    confidence: p.confidence,
    known_treatment: p.known_treatment,
    evidence: {
      tier: p.tier,
      tier_label: TIER_LABEL[p.tier],
      score_basis: SCORE_BASIS[p.tier],
      sources:
        p.tier <= 2 ? ['ChEMBL', 'Orphanet', 'DrugBank', 'PubMed']
      : p.tier === 3 ? ['ChEMBL', 'Orphanet']
      :                ['ChEMBL'],
      papers: pickPapers(seed, paperCount),
    },
  }
}

// ═════════════════════════════════════════════════════════════════════════════
// ROADMAP GENERATOR
// ═════════════════════════════════════════════════════════════════════════════
const DRUG_PROFILES = {
  Luspatercept: {
    mechanism: 'Recombinant fusion protein that binds TGF-β superfamily ligands, enhancing late-stage erythroid maturation and reducing ineffective erythropoiesis',
    mw: 76700, bioavailability: 'SC injection', halflife: '11 days',
    side_effects: ['Bone pain', 'Arthralgia', 'Fatigue', 'Hypertension'],
  },
  Deferasirox: {
    mechanism: 'Tridentate iron chelator — selectively binds Fe³⁺ (2:1 stoichiometry), reducing labile plasma iron and preventing oxidative tissue damage',
    mw: 373.4, bioavailability: '70% oral', halflife: '8–16 h',
    side_effects: ['Hepatotoxicity', 'Nephrotoxicity', 'GI disturbance', 'Skin rash'],
  },
  Hydroxyurea: {
    mechanism: 'Ribonucleotide reductase inhibitor — induces fetal hemoglobin (HbF) via NO-mediated soluble guanylate cyclase activation in erythroid progenitors',
    mw: 76.05, bioavailability: '100% oral', halflife: '3–4 h',
    side_effects: ['Myelosuppression', 'GI upset', 'Skin hyperpigmentation'],
  },
  Deferiprone: {
    mechanism: 'Bidentate oral iron chelator (3:1 Fe³⁺ binding) — crosses cell membranes to access intracellular iron pools, particularly effective for cardiac iron',
    mw: 139.2, bioavailability: '>90% oral', halflife: '1.9 h',
    side_effects: ['Agranulocytosis', 'Arthralgia', 'Elevated ALT'],
  },
  Deferoxamine: {
    mechanism: 'Hexadentate iron chelator (1:1 Fe³⁺ binding) — derived from Streptomyces pilosus, mobilizes storage iron via urinary and biliary excretion',
    mw: 560.7, bioavailability: 'SC/IV only', halflife: '6 h',
    side_effects: ['Injection-site reaction', 'Ototoxicity', 'Retinal toxicity'],
  },
  Voxelotor: {
    mechanism: 'Hemoglobin S polymerization inhibitor — covalently binds to the N-terminal valine of HbS α-chain, increasing oxygen affinity and preventing red cell sickling',
    mw: 337.4, bioavailability: '≥80% oral', halflife: '35–37 h',
    side_effects: ['Headache', 'Diarrhea', 'Abdominal pain'],
  },
  Emicizumab: {
    mechanism: 'Humanized bispecific monoclonal antibody that bridges activated factor IX and factor X, restoring the function of missing factor VIII in hemophilia A',
    mw: 145600, bioavailability: 'SC injection', halflife: '~28 days',
    side_effects: ['Injection-site reactions', 'Thrombotic microangiopathy (with aPCC)'],
  },
}

const genericProfile = (name) => ({
  mechanism: `${name} — mechanism of action under investigation for this indication. GNN model identified pathway-level connectivity through shared gene targets with established treatments.`,
  mw: null, bioavailability: 'See label', halflife: 'Varies',
  side_effects: ['See prescribing information'],
})

const buildPhases = (drugName, diseaseName, seed) => [
  {
    id: 1,
    name: 'In-silico Validation',
    duration: '2–4 weeks',
    warnings: [],
    experiments: [
      `Docking simulation of ${drugName} against target proteins (AutoDock Vina, Schrödinger Glide)`,
      `Molecular dynamics run (100 ns) — assess binding stability under physiological conditions`,
      `Network propagation analysis across the ${diseaseName} subgraph`,
      `ADMET prediction (SwissADME, pkCSM) for repurposing feasibility`,
    ],
    metrics: [
      'Binding affinity ΔG < −7 kcal/mol for ≥2 targets',
      'RMSD < 2.5 Å over last 50 ns of MD trajectory',
      'Predicted BBB permeability aligned with target tissue',
      'GNN confidence score confirmed on held-out validation split',
    ],
    outcome: `Computational evidence ranking ${drugName} among top candidates, supporting advancement to biochemical validation.`,
    papers: pickPapers(seed, 2),
  },
  {
    id: 2,
    name: 'Biochemical Assays',
    duration: '2–3 months',
    warnings: [],
    experiments: [
      'Target-binding assay (SPR or ITC) — determine Kd, kon, koff',
      'Cell-free enzyme inhibition — generate IC50 dose-response curves',
      'Thermal shift assay (DSF) for target engagement confirmation',
      'Orthogonal confirmation via competitive displacement',
    ],
    metrics: [
      'Kd < 1 µM against primary target',
      'IC50 within clinically achievable plasma concentrations',
      'Selectivity ratio > 10× over nearest off-target',
      'Reproducibility across ≥3 independent experimental runs',
    ],
    outcome: `Confirmed direct engagement of ${drugName} with disease-relevant targets at concentrations supporting further preclinical work.`,
    papers: pickPapers(seed + 2, 2),
  },
  {
    id: 3,
    name: 'Preclinical (Cell & Animal)',
    duration: '6–12 months',
    warnings: [
      'Requires IACUC approval and GLP-compliant facility',
      'Monitor for species-specific off-target effects (rodent vs. human)',
      'Formulation stability must be validated prior to chronic dosing',
    ],
    experiments: [
      `Patient-derived iPSC models recapitulating the ${diseaseName} phenotype`,
      'Transgenic mouse model — dose-ranging study (3 dose arms + vehicle control)',
      'Pharmacokinetic profiling: Cmax, AUC, Tmax across oral and IV routes',
      'Histopathology of target organs at 4, 12, and 26 weeks',
    ],
    metrics: [
      '≥50% improvement in disease phenotype vs. vehicle (p < 0.01)',
      'No-observed-adverse-effect level (NOAEL) identified',
      'Dose–response linearity across target exposure range',
      'Biomarker response consistent with proposed mechanism',
    ],
    outcome: 'Preclinical package supporting IND submission — demonstrating efficacy at tolerable doses with a defined therapeutic window.',
    papers: pickPapers(seed + 4, 2),
  },
  {
    id: 4,
    name: 'Translational / First-in-Patient',
    duration: '18–36 months',
    warnings: [
      'IND approval required — FDA pre-IND meeting recommended',
      'Orphan drug designation strongly advised for rare-disease indications',
      'Site IRB approval and patient informed consent per GCP',
    ],
    experiments: [
      `Phase I safety & tolerability — 12–24 patients with ${diseaseName}`,
      'Dose-escalation (3+3 design) with embedded PK sub-study',
      'Exploratory Phase II: biomarker-driven efficacy endpoints',
      'Natural-history cohort comparison for rare-disease context',
    ],
    metrics: [
      'Acceptable safety profile with no Grade 4 adverse events attributable to drug',
      'PK parameters in patients aligned with preclinical predictions',
      '≥30% of patients achieving pre-specified biomarker endpoint',
      'Quality-of-life improvement on validated PRO instrument',
    ],
    outcome: 'Translational data package supporting pivotal Phase III design and regulatory pathway (FDA Breakthrough / EMA PRIME eligibility).',
    papers: pickPapers(seed + 6, 1),
  },
]

// RoadmapPanel expects different paper field names than the table evidence panel
const reshapePapers = (phase) => ({
  ...phase,
  papers: phase.papers.map(p => ({
    pubmed_id: p.pmid,
    pubmed_url: `https://pubmed.ncbi.nlm.nih.gov/${p.pmid}/`,
    title: p.t,
    authors: p.a,
    journal: p.j,
    year: p.y,
  })),
})

const buildRoadmap = (drugName, diseaseName, confidence) => {
  const seed = drugName.length + (diseaseName?.length || 0)
  const profile = DRUG_PROFILES[drugName] || genericProfile(drugName)
  return {
    drug_name: drugName,
    confidence_score: confidence,
    drug_profile: profile,
    phases: buildPhases(drugName, diseaseName, seed).map(reshapePapers),
  }
}

// ═════════════════════════════════════════════════════════════════════════════
// PUBLIC API
// ═════════════════════════════════════════════════════════════════════════════
export const getHealth = () =>
  USE_MOCK
    ? mockOk({ status: 'ok', model_ready: true, version: '1.0.0-demo' }, 280)
    : api.get('/api/health')

export const getDisease = (orphaNum) => {
  if (!USE_MOCK) return api.get(`/api/disease/${orphaNum}`)
  const d = DISEASES[orphaNum]
  if (!d) return Promise.reject({ response: { data: { error: `Disease ORPHA:${orphaNum} not in catalog` } } })
  return mockOk(d, 320)
}

export const predictDrugs = (diseaseId, topK) => {
  if (!USE_MOCK) return api.post('/api/predict', { disease_id: diseaseId, top_k: topK })
  const orphaNum = String(diseaseId).replace('ORPHA:', '')
  const raw = PREDICTIONS[orphaNum] || genericPredictions(orphaNum)
  const predictions = raw
    .slice(0, topK)
    .map((p, i) => expandPrediction(p, i + 1, orphaNum))
  return mockOk({
    disease_id: diseaseId,
    total_candidates: raw.length,
    top_k: topK,
    predictions,
  }, 650)
}

// ═════════════════════════════════════════════════════════════════════════════
// KNOWLEDGE SUBGRAPH — Disease → Gene → Drug for a given disease
// ═════════════════════════════════════════════════════════════════════════════
const buildSubgraph = (orphaNum, topK = 10) => {
  const disease = DISEASES[orphaNum]
  if (!disease) return { nodes: [], links: [] }

  const drugs = (PREDICTIONS[orphaNum] || genericPredictions(orphaNum)).slice(0, topK)
  const geneCount = disease.genes.length

  const nodes = []
  const links = []

  // disease node
  nodes.push({
    id: `D:${disease.orpha_id}`,
    type: 'disease',
    label: disease.name,
    group: 1,
  })

  // gene nodes + disease↔gene edges
  disease.genes.forEach(g => {
    nodes.push({
      id: `G:${g.symbol}`,
      type: 'gene',
      label: g.symbol,
      fullName: g.name,
      group: 2,
    })
    links.push({
      source: `D:${disease.orpha_id}`,
      target: `G:${g.symbol}`,
      type: 'associated_with',
    })
  })

  // drug nodes + drug↔gene edges (1–3 deterministic gene targets per drug)
  drugs.forEach((d, i) => {
    nodes.push({
      id: `R:${d.chembl_id}`,
      type: 'drug',
      label: d.name,
      chemblId: d.chembl_id,
      confidence: d.confidence,
      known: d.known_treatment,
      group: d.known_treatment ? 3 : 4,
    })
    const targetCount = d.tier <= 2 ? 3 : d.tier === 3 ? 2 : 1
    for (let k = 0; k < targetCount; k++) {
      const geneIdx = (i * 3 + k * 7 + parseInt(orphaNum, 10)) % geneCount
      links.push({
        source: `R:${d.chembl_id}`,
        target: `G:${disease.genes[geneIdx].symbol}`,
        type: 'targets',
      })
    }
  })

  return { nodes, links }
}

export const getGraph = (diseaseId, topK = 10) => {
  if (!USE_MOCK) return api.get('/api/graph')
  const orphaNum = String(diseaseId || '').replace('ORPHA:', '')
  return mockOk(buildSubgraph(orphaNum, topK), 250)
}

export const getRoadmap = (drugName, diseaseName, confidence) => {
  if (!USE_MOCK) {
    return api.post('/api/roadmap', {
      drug_name: drugName, disease_name: diseaseName, confidence_score: confidence,
    })
  }
  return mockOk(buildRoadmap(drugName, diseaseName, confidence), 900)
}
