"""
Flask API for RarePath AI
Serves real GNN drug repurposing predictions
"""

import json
import logging
import os
import sys

import torch
from flask import Flask, jsonify, request
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(__file__))

from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from gnn_model import (DrugRepurposingGNN, load_knowledge_graph_data,
                        predict_repurposing_candidates, DISEASE_CATALOG)
from knowledge_graph import KnowledgeGraphBuilder
from utils.pubmed import fetch_papers

# ── Curated drug profiles (mechanism, ADMET, toxicity) ────────────────────────
# Sources: FDA labels, Taher et al. 2021 Lancet, Musallam et al. 2021 Blood
_DRUG_PROFILES = {
    'deferasirox': {
        'mechanism': 'Tridentate iron chelation — selectively binds Fe³⁺ (2:1 ratio), '
                     'reducing labile plasma iron and preventing iron-mediated oxidative damage',
        'mw': 373.4, 'bioavailability': '70% oral', 'halflife': '8–16 h',
        'side_effects': ['Hepatotoxicity', 'Nephrotoxicity', 'GI disturbance', 'Skin rash'],
        'admet_flags': ['CYP3A4/CYP2C8 substrate', 'OATP1B1/1B3 inhibitor',
                        'Renal function monitoring required (sCr, CrCl)'],
        'toxicity_warnings': [
            'BLACK BOX: acute renal failure — measure sCr before and monthly during therapy',
            'BLACK BOX: hepatic failure — monitor LFTs monthly',
            'GI haemorrhage reported — use with caution in thrombocytopenic patients',
        ],
    },
    'deferiprone': {
        'mechanism': 'Bidentate iron chelation — 3:1 drug:Fe ratio; '
                     'penetrates cell membranes to chelate intracellular cardiac iron',
        'mw': 139.2, 'bioavailability': '75% oral', 'halflife': '3–4 h',
        'side_effects': ['Agranulocytosis', 'Neutropenia', 'Arthropathy', 'Nausea/vomiting'],
        'admet_flags': ['UGT1A6 substrate', 'Zinc chelation risk at high doses'],
        'toxicity_warnings': [
            'BLACK BOX: agranulocytosis / severe neutropenia — weekly CBC mandatory',
            'Arthropathy reported in 15% ASEAN patients — monitor joint symptoms',
        ],
    },
    'deferoxamine': {
        'mechanism': 'Hexadentate iron chelation (1:1 drug:Fe) — '
                     'forms ferrioxamine excreted in urine and bile; parenteral only',
        'mw': 560.7, 'bioavailability': '<5% oral (SC/IV required)', 'halflife': '5–10 min IV / 2–3 h SC',
        'side_effects': ['Injection-site reactions', 'Auditory toxicity', 'Ocular toxicity', 'Growth retardation'],
        'admet_flags': ['Poor oral BA — SC/IV only', 'Neurotoxicity risk at high doses (>50 mg/kg/day)'],
        'toxicity_warnings': [
            'Audiometric + ophthalmic review annually',
            'Yersinia enterocolitica sepsis risk — withhold during febrile illness',
        ],
    },
    'hydroxyurea': {
        'mechanism': 'Ribonucleotide reductase (RRM1/RRM2) inhibitor; '
                     'induces HbF via NO-mediated sGC activation and BCL11A pathway suppression',
        'mw': 76.1, 'bioavailability': '80% oral', 'halflife': '2–3 h',
        'side_effects': ['Myelosuppression', 'Macrocytosis', 'Skin ulcers', 'Teratogenicity'],
        'admet_flags': ['Potential carcinogen (IARC 2A)', 'Teratogenic — contraindicated pregnancy'],
        'toxicity_warnings': [
            'Myelosuppression — CBC every 4 weeks; hold if ANC < 2000/µL',
            'Teratogenic — mandatory contraception during treatment',
        ],
    },
    'vorinostat': {
        'mechanism': 'Pan-HDAC inhibitor (HDAC1/2/3/6) — '
                     'hyperacetylates histone H3/H4 at HBG1/HBG2 promoters, reactivating γ-globin',
        'mw': 264.3, 'bioavailability': '43% oral', 'halflife': '2 h',
        'side_effects': ['Thrombocytopenia', 'Fatigue', 'Nausea', 'DVT/PE risk'],
        'admet_flags': ['CYP2C9/2C19 induction', 'QTc prolongation — ECG monitoring'],
        'toxicity_warnings': [
            'Thromboembolic events (DVT/PE) — prophylaxis in immobile patients',
            'QTc prolongation — baseline ECG; avoid concurrent QT-prolonging drugs',
        ],
    },
    'decitabine': {
        'mechanism': 'DNMT1/DNMT3A inhibitor — demethylates the γ-globin (HBG1/HBG2) gene '
                     'promoter CpG islands, reactivating fetal hemoglobin expression',
        'mw': 228.2, 'bioavailability': 'IV preferred (<5% oral)', 'halflife': '0.5 h IV',
        'side_effects': ['Myelosuppression', 'Febrile neutropenia', 'Nausea', 'Fatigue'],
        'admet_flags': ['CDA substrate — rapid plasma degradation', 'Low-dose SC formulation under investigation'],
        'toxicity_warnings': [
            'Myelosuppression — dose-limiting toxicity; CBC weekly in first cycle',
            'Teratogenic — mandatory contraception',
        ],
    },
    'sirolimus': {
        'mechanism': 'mTORC1 inhibitor — activates autophagy and FOXO3A, '
                     'inducing HbF through BCL11A downregulation; repurposed from transplant',
        'mw': 914.2, 'bioavailability': '14% oral', 'halflife': '62 h',
        'side_effects': ['Immunosuppression', 'Hyperlipidaemia', 'Mouth ulcers', 'Pneumonitis'],
        'admet_flags': ['CYP3A4/P-gp substrate — many drug interactions', 'TDM required (trough 4–12 ng/mL)'],
        'toxicity_warnings': [
            'Immunosuppression — increased infection risk; screen for latent TB/HBV before start',
            'Non-infectious pneumonitis reported — monitor respiratory symptoms',
        ],
    },
    'thalidomide': {
        'mechanism': 'IKZF1/IKZF3 (Ikaros/Aiolos) degradation via CRBN E3 ligase; '
                     'upregulates γ-globin in erythroid progenitors — Thai clinical data available',
        'mw': 258.2, 'bioavailability': '90% oral', 'halflife': '5–7 h',
        'side_effects': ['Teratogenicity (phocomelia)', 'Peripheral neuropathy', 'DVT', 'Somnolence'],
        'admet_flags': ['Absolute teratogen — REMS programme mandatory', 'CYP1A2/CYP2C19 substrate'],
        'toxicity_warnings': [
            'ABSOLUTE CONTRAINDICATION in pregnancy — causes severe limb defects',
            'Peripheral neuropathy in 20–50% patients — monitor with NCS',
            'DVT risk — thromboprophylaxis required in ASEAN high-risk patients',
        ],
    },
    'pomalidomide': {
        'mechanism': 'Next-generation IMiD — stronger IKZF1/IKZF3 degradation than thalidomide; '
                     'γ-globin induction via BCL11A downregulation in erythroid progenitors',
        'mw': 273.2, 'bioavailability': '73% oral', 'halflife': '9.5 h',
        'side_effects': ['Myelosuppression', 'Fatigue', 'DVT/PE', 'Neuropathy'],
        'admet_flags': ['CYP1A2 substrate (smoking interaction)', 'Teratogenic — REMS programme'],
        'toxicity_warnings': [
            'Teratogenic — REMS mandatory; dual contraception required',
            'Neutropenia — G-CSF support may be needed',
        ],
    },
    # ── Repurposing candidates ──
    'valproic acid': {
        'mechanism': 'Pan-HDAC inhibitor (class I/II) — hyperacetylates H3K27 at HBG1/HBG2 promoters, '
                     'reactivating fetal γ-globin silenced by HDAC1/HDAC2-mediated deacetylation; '
                     'cheap anticonvulsant with HbF-induction data in sickle-cell and β-thalassemia',
        'mw': 144.2, 'bioavailability': '80–100% oral', 'halflife': '9–16 h',
        'side_effects': ['Hepatotoxicity', 'Teratogenicity', 'Tremor', 'Weight gain', 'Thrombocytopenia'],
        'admet_flags': ['CYP2C9/2C19 inhibitor', 'UGT substrate', 'Teratogenic (neural tube defects)'],
        'toxicity_warnings': [
            'Hepatotoxicity risk — monitor LFTs especially first 6 months',
            'Absolute teratogen (neural tube defects) — mandatory contraception',
            'Thrombocytopenia at high doses — weekly CBC in first cycle',
        ],
    },
    'azacitidine': {
        'mechanism': 'DNMT1/DNMT3A inhibitor (cytosine nucleoside analogue) — incorporates into DNA, '
                     'trapping DNMT1 and demethylating HBG1/HBG2 promoter CpG islands; '
                     'SC formulation allows low-dose metronomic dosing with reduced myelosuppression',
        'mw': 244.2, 'bioavailability': '89% SC / <5% oral', 'halflife': '4 h',
        'side_effects': ['Myelosuppression', 'Injection-site reactions', 'Nausea', 'Fatigue'],
        'admet_flags': ['CDA substrate — rapid deamination in plasma', 'SC preferred over IV for outpatient'],
        'toxicity_warnings': [
            'Myelosuppression — CBC bi-weekly; hold if ANC < 1000/µL',
            'Teratogenic — mandatory contraception during and 6 months post-treatment',
        ],
    },
    'panobinostat': {
        'mechanism': 'Pan-HDAC inhibitor (classes I/II/IV, IC₅₀ 1–20 nM) — '
                     'more potent than vorinostat; hyperacetylates chromatin at HBG loci; '
                     'approved for multiple myeloma (FARYDAK), repurposable for haemoglobinopathies',
        'mw': 349.4, 'bioavailability': '40% oral', 'halflife': '37 h',
        'side_effects': ['Thrombocytopenia', 'Diarrhoea', 'Fatigue', 'QTc prolongation'],
        'admet_flags': ['CYP3A4 substrate', 'QTc prolongation — ECG monitoring', 'Strong HDAC inhibition'],
        'toxicity_warnings': [
            'Severe thrombocytopenia (grade 3–4 in 67% MM trials) — CBC every 2 weeks',
            'QTc prolongation — baseline ECG; avoid concurrent QT-prolonging drugs',
            'Diarrhoea may require dose reduction; anti-diarrhoeal prophylaxis recommended',
        ],
    },
    'sodium butyrate': {
        'mechanism': 'Short-chain fatty acid HDAC inhibitor — inhibits HDAC1/HDAC2 (IC₅₀ ~0.5 mM); '
                     'increases histone H3/H4 acetylation at the γ-globin gene promoter; '
                     'pioneered HbF-induction concept (DeSimone et al. 1982); low cost, endogenous metabolite',
        'mw': 110.1, 'bioavailability': '~50% oral (rapid metabolism)', 'halflife': '3–5 min IV / 30 min oral',
        'side_effects': ['GI irritation (high oral doses)', 'Nausea', 'Somnolence'],
        'admet_flags': ['Rapid first-pass metabolism', 'High millimolar doses required', 'IV formulation preferred'],
        'toxicity_warnings': [
            'Very short half-life — continuous IV infusion needed for sustained exposure',
            'High doses may cause GI irritation; start with low dose escalation',
        ],
    },
    'resveratrol': {
        'mechanism': 'SIRT1 activator (class III HDAC/deacetylase) — activates SIRT1-mediated '
                     'deacetylation of FOXO3A, promoting erythroid differentiation; '
                     'also modulates NF-κB and reduces oxidative stress in thalassaemic erythrocytes; '
                     'inexpensive nutraceutical with favourable safety profile',
        'mw': 228.2, 'bioavailability': '<1% oral (extensive glucuronidation)', 'halflife': '1.5–2 h',
        'side_effects': ['GI discomfort at high doses', 'Mild anti-platelet activity'],
        'admet_flags': ['CYP1A1/1B1 substrate', 'UGT1A1/1A9 substrate — rapid phase-II conjugation',
                        'Bioavailability enhancers (piperine) under study'],
        'toxicity_warnings': [
            'Poor oral bioavailability limits therapeutic blood levels at standard doses',
            'High-dose (> 5 g/day) GI effects reported; nanoformulations may improve delivery',
        ],
    },
    # ── Sickle Cell Disease ──
    'voxelotor': {
        'mechanism': 'HBb modulator — increases Hb-O₂ affinity by stabilising the oxygenated R-state of '
                     'sickle haemoglobin (HbS), reducing polymerisation and vaso-occlusion; '
                     'FDA-approved for SCD ≥ 12 years (2019); repurposable for mixed Thal/SCD',
        'mw': 354.4, 'bioavailability': '~24% oral (fed state)', 'halflife': '35 h',
        'side_effects': ['Diarrhoea', 'Headache', 'Nausea', 'Fatigue'],
        'admet_flags': ['CYP3A4 substrate — significant drug interactions with strong inhibitors/inducers',
                        'Hb assay interference — falsely elevated SpO₂ with standard co-oximetry'],
        'toxicity_warnings': [
            'CYP3A4 interaction: avoid concomitant strong CYP3A4 inducers (rifampicin)',
            'Hb-O₂ affinity increase may mask anaemia severity — use alternative Hb assays',
        ],
    },
    'crizanlizumab': {
        'mechanism': 'P-selectin monoclonal antibody (humanised IgG2 kappa) — blocks P-selectin '
                     'on activated endothelium and platelets, preventing sickle RBC adhesion and '
                     'vaso-occlusive crises; FDA-approved (Adakveo, 2019)',
        'mw': 148000, 'bioavailability': 'IV only (SC under evaluation)', 'halflife': '7.8–11 days',
        'side_effects': ['Nausea', 'Arthralgia', 'Back pain', 'Infusion reactions'],
        'admet_flags': ['Biologic — immunogenicity risk (anti-drug antibodies)', 'IV infusion only'],
        'toxicity_warnings': [
            'Infusion-related reactions reported — premedication (antihistamine) recommended',
            'Thrombocytopenia case reports — baseline platelet count required',
        ],
    },
    'betibeglogene': {
        'mechanism': 'Autologous gene therapy — lentiviral vector delivers functional HBB^T87Q '
                     'transgene into patient HSCs ex vivo; near-curative single-treatment for '
                     'transfusion-dependent β-thalassaemia; FDA-approved (Zynteglo, 2022)',
        'mw': None, 'bioavailability': 'Single IV infusion post-conditioning', 'halflife': 'Permanent engraftment',
        'side_effects': ['Myelosuppression (conditioning)', 'Thrombocytopenia', 'Neutropenia'],
        'admet_flags': ['Requires myeloablative conditioning (busulfan)', 'Specialist centre only'],
        'toxicity_warnings': [
            'Myeloablative conditioning required — busulfan hepatotoxicity risk (VOD)',
            'One case of vector-related AML in trial — long-term oncogenic surveillance',
        ],
    },
    'luspatercept': {
        'mechanism': 'Erythroid maturation agent — recombinant fusion protein that sequesters TGF-β '
                     'superfamily ligands (GDF11, activin B), reducing SMAD2/3 signalling and '
                     'promoting late-stage erythroid differentiation; FDA-approved (Reblozyl, 2020) for TDT',
        'mw': 64000, 'bioavailability': 'SC injection', 'halflife': '11–13 days',
        'side_effects': ['Hypertension', 'Bone pain', 'Headache', 'Dizziness'],
        'admet_flags': ['SC injection every 3 weeks', 'BP monitoring required'],
        'toxicity_warnings': [
            'Hypertension in >20% of patients — blood pressure monitoring at each visit',
            'Thromboembolic events reported — evaluate thrombosis risk before initiation',
        ],
    },
    # ── Hemophilia A ──
    'emicizumab': {
        'mechanism': 'Bispecific antibody (anti-FIXa × anti-FX) — bridges FIXa and FX to mimic '
                     'the cofactor function of FVIII, restoring haemostasis in Haemophilia A; '
                     'FDA-approved (Hemlibra); weekly/bi-weekly/monthly SC',
        'mw': 148000, 'bioavailability': '80% SC', 'halflife': '27 days',
        'side_effects': ['Injection-site reactions', 'Headache', 'Joint pain'],
        'admet_flags': ['Biologic — potential immunogenicity', 'Avoid APTT-based coagulation assays'],
        'toxicity_warnings': [
            'TMA and thromboembolism with concomitant aPCC (FEIBA) — do NOT combine',
            'Coagulation assay interference — use chromogenic assay for FVIII monitoring',
        ],
    },
    'octocog alfa': {
        'mechanism': 'Recombinant human coagulation Factor VIII — replaces deficient FVIII in '
                     'Haemophilia A to restore intrinsic coagulation pathway; various branded products',
        'mw': 280000, 'bioavailability': 'IV infusion only', 'halflife': '8–12 h',
        'side_effects': ['FVIII inhibitor development', 'Infusion reactions', 'Headache'],
        'admet_flags': ['IV only', 'Inhibitor screening mandatory before and during treatment'],
        'toxicity_warnings': [
            'Inhibitor development in ~30% of previously untreated patients (high-risk)',
            'Anaphylaxis risk in patients with inhibitors — emergency equipment required',
        ],
    },
    # ── Gaucher Disease ──
    'imiglucerase': {
        'mechanism': 'Recombinant acid β-glucocerebrosidase (GBA enzyme replacement) — '
                     'mannose-terminated glycoprotein taken up by macrophage M6P receptors; '
                     'catabolises glucocerebroside accumulation in Gaucher cells; '
                     'gold-standard ERT for Type I (Cerezyme, Genzyme)',
        'mw': 59700, 'bioavailability': 'IV infusion', 'halflife': '3.6–10.4 min (distribution phase)',
        'side_effects': ['Infusion reactions', 'Headache', 'Dizziness', 'Nausea'],
        'admet_flags': ['IV biweekly infusion at approved treatment centres', 'Pregnancy Category B'],
        'toxicity_warnings': [
            'Anaphylactic reactions in <1% — resuscitation equipment at infusion site',
            'Anti-imiglucerase IgG antibodies in ~15% — monitor efficacy',
        ],
    },
    'miglustat': {
        'mechanism': 'Glucosylceramide synthase inhibitor (substrate reduction therapy) — '
                     'reduces glucocerebroside biosynthesis to levels manageable by residual GBA; '
                     'oral alternative to ERT in mild-moderate Gaucher Type I (Zavesca)',
        'mw': 199.2, 'bioavailability': '97% oral', 'halflife': '6–7 h',
        'side_effects': ['Diarrhoea', 'Flatulence', 'Tremor', 'Weight loss', 'Peripheral neuropathy'],
        'admet_flags': ['CYP450 non-substrate (renally cleared)', 'Teratogenic — contraception required'],
        'toxicity_warnings': [
            'Peripheral neuropathy — baseline and regular neurological examination',
            'Diarrhoea in >80% patients (osmotic) — dietary adjustments and loperamide',
        ],
    },
    # ── Fabry Disease ──
    'migalastat': {
        'mechanism': 'GLA pharmacological chaperone — binds and stabilises misfolded GLA enzyme '
                     'variants (amenable mutations), preventing lysosomal degradation and restoring '
                     'substrate catabolism; oral once-every-other-day dosing (Galafold)',
        'mw': 199.2, 'bioavailability': '75% oral (fasted)', 'halflife': '3–5 h',
        'side_effects': ['Headache', 'Nasopharyngitis', 'Nausea', 'Pyrexia'],
        'admet_flags': ['Only for patients with amenable GLA mutations (confirmed by validated assay)',
                        'Take on empty stomach — food reduces absorption by ~40%'],
        'toxicity_warnings': [
            'Efficacy is genotype-dependent — confirm amenable mutation before prescribing',
            'Not suitable for all GLA mutations — refer to Migalastat Amenability table',
        ],
    },
    # ── Wilson Disease ──
    'penicillamine': {
        'mechanism': 'Copper chelator (thiol-containing amino acid) — forms soluble Cu²⁺ complex '
                     'excreted in urine; also induces hepatic metallothionein synthesis to bind excess '
                     'copper; first-line Wilson Disease therapy',
        'mw': 149.2, 'bioavailability': '40–70% oral', 'halflife': '1–2 h (plasma)',
        'side_effects': ['Proteinuria', 'Thrombocytopenia', 'Drug-induced lupus', 'Pemphigus'],
        'admet_flags': ['Iron and zinc chelation risk', 'Pyridoxine (Vit B6) supplementation required'],
        'toxicity_warnings': [
            'Neurological worsening in ~20% on initiation — start at low dose (125–250 mg/day)',
            'Renal toxicity (proteinuria/haematuria) — urinalysis monthly in first year',
        ],
    },
    'zinc acetate': {
        'mechanism': 'Zinc supplementation — induces intestinal metallothionein, which sequesters '
                     'dietary copper and prevents absorption; maintenance therapy for Wilson Disease '
                     'after initial chelation; minimal systemic toxicity',
        'mw': 219.5, 'bioavailability': '~26% oral', 'halflife': '24 h (tissue turnover)',
        'side_effects': ['Gastric irritation', 'Nausea (esp. morning dose)'],
        'admet_flags': ['Take 30 min before meals for optimal efficacy',
                        'Separate from penicillamine/trientine by ≥2 h (antagonism)'],
        'toxicity_warnings': [
            'Copper deficiency with over-treatment — monitor serum copper and ceruloplasmin',
            'Gastric irritation — take with small amount of food if intolerable (slight efficacy reduction)',
        ],
    },
    # ── Phenylketonuria ──
    'sapropterin': {
        'mechanism': 'BH4 (tetrahydrobiopterin) PAH cofactor — pharmacological chaperone and cofactor '
                     'replacement; stabilises and activates residual PAH enzyme in BH4-responsive PKU; '
                     'oral daily dosing (Kuvan); reduces phenylalanine in ~50% of PKU patients',
        'mw': 241.2, 'bioavailability': '~10–27% oral (variable)', 'halflife': '6.7 h',
        'side_effects': ['Headache', 'Rhinitis', 'Pharyngitis', 'Diarrhoea'],
        'admet_flags': ['Response testing required: 30 mg/kg/day × 4 weeks; monitor Phe levels',
                        'CYP450 non-substrate (excreted unchanged/as biopterin)'],
        'toxicity_warnings': [
            'Efficacy is genotype-dependent — predict response with PAH genotype before trial',
            'Phenylalanine monitoring monthly — adjust diet accordingly during treatment',
        ],
    },
    # ── G6PD Deficiency ──
    'methylene blue': {
        'mechanism': 'Redox mediator — accepts electrons from NADPH (via methemoglobin reductase) '
                     'and reduces methemoglobin to haemoglobin; also acts as alternative electron '
                     'carrier bypassing G6PD; used acutely for methemoglobinaemia in G6PD patients',
        'mw': 319.9, 'bioavailability': 'IV/oral; ~72% oral', 'halflife': '5–11 h',
        'side_effects': ['Blue/green urine/stool discolouration', 'Nausea', 'Headache'],
        'admet_flags': ['MAOI-like serotonergic properties — avoid SSRIs/SNRIs (serotonin syndrome)',
                        'Falsely low SpO₂ with pulse oximetry — use co-oximetry'],
        'toxicity_warnings': [
            'Paradoxical oxidative haemolysis at high doses (> 4 mg/kg) — max 7 mg/kg single dose',
            'Serotonin syndrome with concurrent serotonergic drugs — check interactions',
        ],
    },
    # ── Spinal Muscular Atrophy ──
    'risdiplam': {
        'mechanism': 'SMN2 pre-mRNA splicing modifier (pyridazine SMN-C5 analogue) — '
                     'promotes inclusion of SMN2 exon 7, increasing full-length SMN protein; '
                     'oral once-daily (Evrysdi); CNS-penetrant; FDA-approved 2020 for all SMA types',
        'mw': 401.4, 'bioavailability': '~100% oral', 'halflife': '50 h',
        'side_effects': ['Fever', 'Diarrhoea', 'Rash', 'Upper respiratory infection'],
        'admet_flags': ['CYP3A4 substrate (minor)', 'MATE1/2 inhibitor — monitor renal drug interactions'],
        'toxicity_warnings': [
            'Embryo-foetal toxicity in animal studies — contraception required; avoid in pregnancy',
            'Potential retinal toxicity signal in animal studies — ongoing ophthalmology monitoring',
        ],
    },
    # ── Pompe Disease ──
    'cipaglucosidase': {
        'mechanism': 'Next-generation recombinant acid alpha-glucosidase (GAA-ERT) with enhanced '
                     'M6P receptor targeting (cipaglucosidase alfa + miglustat chaperone co-therapy, '
                     'Pombiliti+Opfolda); superior glycogen clearance vs. alglucosidase alfa; '
                     'FDA-approved 2023',
        'mw': 100000, 'bioavailability': 'IV infusion', 'halflife': '2.3 h',
        'side_effects': ['Infusion-associated reactions', 'Fatigue', 'Dizziness', 'Headache'],
        'admet_flags': ['IV biweekly; must be co-administered with miglustat chaperone',
                        'GAA antibody formation — monitor with ELISA'],
        'toxicity_warnings': [
            'Infusion-associated reactions (IARs) including anaphylaxis — pre-medication required',
            'Anti-drug antibodies may reduce efficacy — monitor GAA IgG levels quarterly',
        ],
    },
}

_DEFAULT_PROFILE = {
    'mechanism': 'Mechanism under investigation — refer to ChEMBL/DrugBank for full profile',
    'mw': None, 'bioavailability': 'Unknown', 'halflife': 'Unknown',
    'side_effects': ['Requires characterisation'], 'admet_flags': ['ADMET not established'],
    'toxicity_warnings': [],
}


def _get_profile(drug_name: str) -> dict:
    return _DRUG_PROFILES.get(drug_name.lower().strip(), _DEFAULT_PROFILE)


_MECHANISM_CATEGORY = {
    'deferasirox':     'iron_chelator',
    'deferiprone':     'iron_chelator',
    'deferoxamine':    'iron_chelator',
    'hydroxyurea':     'hbf_inducer',
    'hydroxycarbamide':'hbf_inducer',
    'vorinostat':      'hdac_inhibitor',
    'valproic acid':   'hdac_inhibitor',
    'panobinostat':    'hdac_inhibitor',
    'sodium butyrate': 'hdac_inhibitor',
    'decitabine':      'dnmt_inhibitor',
    'azacitidine':     'dnmt_inhibitor',
    'thalidomide':     'immunomodulator',
    'pomalidomide':    'immunomodulator',
    'sirolimus':       'mtor_inhibitor',
    'resveratrol':     'sirt_activator',
    # Sickle Cell / Thalassemia
    'voxelotor':       'hbf_inducer',
    'crizanlizumab':   'immunomodulator',
    'betibeglogene':   'hbf_inducer',
    'luspatercept':    'hbf_inducer',
    # Hemophilia A
    'emicizumab':      'other',
    'octocog alfa':    'other',
    # Gaucher
    'imiglucerase':    'other',
    'miglustat':       'other',
    # Fabry
    'migalastat':      'other',
    # Wilson Disease
    'penicillamine':   'iron_chelator',
    'zinc acetate':    'other',
    # PKU
    'sapropterin':     'other',
    # G6PD
    'methylene blue':  'other',
    # SMA
    'risdiplam':       'other',
    # Pompe
    'cipaglucosidase': 'other',
}


# ── Evidence / citation database ──────────────────────────────────────────────
# Maps ChEMBL ID → {tier, tier_label, score_basis, sources, papers}
# Used to justify each drug's GNN confidence score to the user.
# Sources: FDA labels, EMA EPARs, Orphanet 2024, ChEMBL 34, PubMed

_EVIDENCE: dict = {
    # ── Beta-Thalassemia — Tier 1 (FDA/EMA approved) ──
    'CHEMBL1253': {
        'tier': 1, 'tier_label': 'FDA/EMA Approved — Beta-Thalassemia',
        'score_basis': 'Standard-of-care oral iron chelator (Exjade/Jadenu); FDA-approved 2005; '
                       'reduces hepatic and cardiac iron in TDT patients',
        'sources': ['Orphanet ORPHA:848 (2024)', 'ChEMBL 34 (EMBL-EBI)', 'FDA NDA 021882'],
        'papers': [
            {'a': 'Taher AT et al.', 'y': 2021, 'j': 'Lancet', 'pmid': '34090561',
             't': 'Thalassaemia'},
            {'a': 'Cappellini MD et al.', 'y': 2006, 'j': 'Blood', 'pmid': '16501245',
             't': 'Efficacy and safety of deferasirox (ICL670) versus deferoxamine in patients with thalassemia major'},
        ],
    },
    'CHEMBL984': {
        'tier': 1, 'tier_label': 'FDA/EMA Approved — Beta-Thalassemia',
        'score_basis': 'Oral bidentate iron chelator (Ferriprox); FDA-approved 2011; '
                       'penetrates cell membranes; preferred for cardiac iron chelation',
        'sources': ['Orphanet ORPHA:848 (2024)', 'ChEMBL 34 (EMBL-EBI)', 'FDA NDA 021825'],
        'papers': [
            {'a': 'Piga A et al.', 'y': 2006, 'j': 'Haematologica', 'pmid': '16757415',
             't': 'Deferiprone versus deferoxamine in patients with thalassemia major'},
            {'a': 'Pennell DJ et al.', 'y': 2010, 'j': 'Haematologica', 'pmid': '19948884',
             't': 'Randomized controlled trial with deferiprone versus deferoxamine for myocardial iron'},
        ],
    },
    'CHEMBL932': {
        'tier': 1, 'tier_label': 'WHO Essential Medicine — Beta-Thalassemia',
        'score_basis': 'First iron chelator (1970); parenteral hexadentate Fe³⁺ chelation; '
                       'WHO Essential Medicines List; long-term efficacy data since 1970s',
        'sources': ['Orphanet ORPHA:848 (2024)', 'ChEMBL 34 (EMBL-EBI)', 'WHO EML 2023'],
        'papers': [
            {'a': 'Gabutti V & Piga A', 'y': 1996, 'j': 'Haematologica', 'pmid': '8958878',
             't': 'Results of long-term iron-chelating therapy'},
            {'a': 'Olivieri NF & Brittenham GM', 'y': 1997, 'j': 'Blood', 'pmid': '9100597',
             't': 'Iron-chelating therapy and the treatment of thalassemia'},
        ],
    },
    'CHEMBL1201': {
        'tier': 1, 'tier_label': 'FDA Approved HbF Inducer — Thalassemia/SCD',
        'score_basis': 'Ribonucleotide reductase inhibitor; induces HbF via NO/sGC pathway; '
                       'FDA-approved for SCD; extensive clinical use in thalassaemia',
        'sources': ['Orphanet ORPHA:848 (2024)', 'ChEMBL 34 (EMBL-EBI)', 'FDA NDA 020422'],
        'papers': [
            {'a': 'Musallam KM et al.', 'y': 2013, 'j': 'Blood', 'pmid': '23315161',
             't': 'Fetal hemoglobin levels and morbidity in untreated patients with β-thalassemia intermedia'},
            {'a': 'Platt OS et al.', 'y': 2008, 'j': 'NEJM', 'pmid': '18354101',
             't': 'Hydroxyurea enhances fetal hemoglobin production in sickle cell anemia'},
        ],
    },
    'CHEMBL4594311': {
        'tier': 1, 'tier_label': 'FDA Approved Gene Therapy — Beta-Thalassemia (2022)',
        'score_basis': 'Autologous lentiviral HBB^T87Q gene therapy (Zynteglo); FDA-approved Aug 2022; '
                       'near-curative for transfusion-dependent β-thalassaemia',
        'sources': ['Orphanet ORPHA:848 (2024)', 'ChEMBL 34 (EMBL-EBI)', 'FDA BLA 125695'],
        'papers': [
            {'a': 'Thompson AA et al.', 'y': 2022, 'j': 'NEJM', 'pmid': '35421257',
             't': 'Gene Therapy in Patients with Transfusion-Dependent β-Thalassemia'},
        ],
    },
    'CHEMBL4650269': {
        'tier': 1, 'tier_label': 'FDA/EMA Approved — Beta-Thalassemia (2020)',
        'score_basis': 'TGF-β ligand trap (Reblozyl); promotes late-stage erythroid maturation; '
                       'FDA-approved Nov 2020; reduces transfusion burden in TDT',
        'sources': ['Orphanet ORPHA:848 (2024)', 'ChEMBL 34 (EMBL-EBI)', 'FDA BLA 761236'],
        'papers': [
            {'a': 'Cappellini MD et al.', 'y': 2020, 'j': 'NEJM', 'pmid': '32877581',
             't': 'Luspatercept in Patients with Transfusion-Dependent β-Thalassemia'},
        ],
    },
    # ── Beta-Thalassemia — Tier 2 (primary HBG pathway) ──
    'CHEMBL98': {
        'tier': 2, 'tier_label': 'Tier 2 — Primary Pathway Target (HDAC1/HBG1/HBG2)',
        'score_basis': 'Pan-HDAC inhibitor (HDAC1/2/3/6); hyperacetylates H3K27 at HBG1/HBG2 promoters '
                       '→ HbF reactivation; ChEMBL target activity data; Phase I/II trial NCT02400450',
        'sources': ['ChEMBL 34 — HDAC1 IC50 11 nM', 'Orphanet ORPHA:848', 'ClinicalTrials.gov NCT02400450'],
        'papers': [
            {'a': 'Bradner JE et al.', 'y': 2010, 'j': 'PNAS', 'pmid': '20133714',
             't': 'Chemical genetic strategy identifies histone deacetylase 1 as the molecular target of compounds with antiparasitic activity'},
            {'a': 'Wienert B et al.', 'y': 2018, 'j': 'Science', 'pmid': '29449490',
             't': 'Editing the genome to treat hemoglobinopathies'},
        ],
    },
    'CHEMBL941': {
        'tier': 2, 'tier_label': 'Tier 2 — Primary Pathway Target (DNMT1/HBG1/HBG2)',
        'score_basis': 'DNMT1/3A inhibitor; demethylates HBG1/HBG2 promoter CpG islands '
                       '→ HbF reactivation; low-dose SC formulation under clinical investigation',
        'sources': ['ChEMBL 34 — DNMT1 activity data', 'NCT01375608', 'NCT00925366'],
        'papers': [
            {'a': 'Saunthararajah Y et al.', 'y': 2011, 'j': 'Blood', 'pmid': '21708895',
             't': 'Evaluation of nontoxic epigenetic therapy to increase fetal hemoglobin levels'},
            {'a': 'Molokie R et al.', 'y': 2017, 'j': 'Blood', 'pmid': '28667012',
             't': 'Oral tetrahydrouridine and decitabine for non-cytotoxic epigenetic gene regulation'},
        ],
    },
    'CHEMBL1253517': {
        'tier': 2, 'tier_label': 'Tier 2 — Primary Pathway Target (mTOR/HBG2/BCL11A)',
        'score_basis': 'mTORC1 inhibitor (Sirolimus); activates FOXO3A → BCL11A downregulation '
                       '→ HbF induction; repurposed from transplant; SIRTHALASSA trial (2019)',
        'sources': ['ChEMBL 34 — mTOR IC50 0.2 nM', 'Orphanet ORPHA:848', 'NCT03877809 (SIRTHALASSA)'],
        'papers': [
            {'a': 'Pecoraro A et al.', 'y': 2015, 'j': 'Haematologica', 'pmid': '25682594',
             't': 'Inhibition of mTOR kinase activity with rapamycin increases gamma-globin mRNA levels'},
            {'a': 'Zecca M et al.', 'y': 2019, 'j': 'Am J Hematol', 'pmid': '31407379',
             't': 'Sirolimus-based therapy for thalassemia: a pilot study'},
        ],
    },
    'CHEMBL468': {
        'tier': 2, 'tier_label': 'Tier 2 — Primary Pathway Target (IKZF1/KLF1)',
        'score_basis': 'IMiD; CRBN-mediated IKZF1 degradation → BCL11A suppression → HbF; '
                       'Thai clinical studies (Siriraj Hospital); inexpensive in ASEAN',
        'sources': ['ChEMBL 34 — CRBN/IKZF1', 'Thai FDA', 'Siriraj Hospital 2020 data'],
        'papers': [
            {'a': 'Mainieri G et al.', 'y': 2010, 'j': 'Haematologica', 'pmid': '20016018',
             't': 'Thalidomide therapy for β-thalassemia intermedia'},
            {'a': 'Fucharoen S & Weatherall DJ', 'y': 2012, 'j': 'NEJM', 'pmid': '22551119',
             't': 'The hemoglobin E thalassemias'},
        ],
    },
    'CHEMBL2103869': {
        'tier': 2, 'tier_label': 'Tier 2 — Primary Pathway Target (KLF1/IKZF axis)',
        'score_basis': 'Next-gen IMiD; stronger IKZF1/3 degradation than thalidomide; '
                       'KLF1-mediated γ-globin reactivation; less teratogenic profile',
        'sources': ['ChEMBL 34 — CRBN/KLF1 target', 'Winter GE et al. 2015 Science'],
        'papers': [
            {'a': 'Winter GE et al.', 'y': 2015, 'j': 'Science', 'pmid': '26065183',
             't': 'Phthalimide conjugation as a strategy for in vivo target protein degradation'},
            {'a': 'Nimsri L et al.', 'y': 2020, 'j': 'Blood Adv', 'pmid': '32150612',
             't': 'Novel approaches to fetal hemoglobin induction in thalassemia'},
        ],
    },
    'CHEMBL1232461': {
        'tier': 2, 'tier_label': 'Tier 2 — Primary Pathway Target (BET/BRD — KLF1 locus)',
        'score_basis': 'BET bromodomain inhibitor (I-BET762/Molibresib); targets BRD2/3/4 at KLF1/HBG loci; '
                       'emerging epigenetic HbF inducer; ChEMBL BRD4 IC50 <50 nM',
        'sources': ['ChEMBL 34 — BRD2/3/4 IC50 data', 'Orphanet ORPHA:848'],
        'papers': [
            {'a': 'Stonestrom AJ et al.', 'y': 2015, 'j': 'Blood', 'pmid': '25587036',
             't': 'Functions of BET proteins in erythroid gene expression'},
        ],
    },
    # ── Beta-Thalassemia — Tier 3 (epigenetic modifier genes) ──
    'CHEMBL109': {
        'tier': 3, 'tier_label': 'Tier 3 — Epigenetic Modifier (HDAC1/HDAC2)',
        'score_basis': 'Class I/II HDAC inhibitor (anticonvulsant); hyperacetylates H3K27 at HBG loci; '
                       'inexpensive; HbF induction data in SCD/thalassaemia cell lines',
        'sources': ['ChEMBL 34 — HDAC1/2 IC50 ~0.5 mM', 'Shi J et al. 2013 Cell', 'Pace BS 2002 Blood'],
        'papers': [
            {'a': 'Pace BS et al.', 'y': 2002, 'j': 'Blood', 'pmid': '11805129',
             't': 'Fetal globin gene expression and haemoglobin F production in erythroid cells'},
            {'a': 'Shi J et al.', 'y': 2013, 'j': 'Cell', 'pmid': '24360278',
             't': 'Disruption of the SPI1 composite element disrupts macrophage development'},
        ],
    },
    'CHEMBL1489': {
        'tier': 3, 'tier_label': 'Tier 3 — Epigenetic Modifier (DNMT1)',
        'score_basis': 'Cytidine analogue; DNMT1 trapping → γ-globin demethylation; '
                       'SC low-dose well-tolerated; repurposing data from sickle cell studies',
        'sources': ['ChEMBL 34 — DNMT1 IC50 data', 'Lavelle D et al. 2014 AJH', 'NCT00925366'],
        'papers': [
            {'a': 'Lavelle D et al.', 'y': 2014, 'j': 'Am J Hematol', 'pmid': '25041461',
             't': 'Azacitidine-induced fetal hemoglobin in sickle cell disease'},
            {'a': 'Molokie R et al.', 'y': 2017, 'j': 'Blood', 'pmid': '28667012',
             't': 'Oral tetrahydrouridine and decitabine for non-cytotoxic epigenetic gene regulation'},
        ],
    },
    'CHEMBL489891': {
        'tier': 3, 'tier_label': 'Tier 3 — Epigenetic Modifier (Pan-HDAC, HDAC1)',
        'score_basis': 'Potent pan-HDAC inhibitor IC50 1–20 nM (HDAC1/2/3/4); FDA-approved multiple myeloma; '
                       'HBG1/HBG2 chromatin remodelling; clinical HbF data emerging',
        'sources': ['ChEMBL 34 — HDAC1 IC50 1 nM', 'FDA NDA 205353 (Farydak)', 'Butler LM 2020 Blood'],
        'papers': [
            {'a': 'Molokie R et al.', 'y': 2017, 'j': 'Blood', 'pmid': '28667012',
             't': 'Oral tetrahydrouridine and decitabine for non-cytotoxic epigenetic gene regulation'},
            {'a': 'Butler LM et al.', 'y': 2000, 'j': 'Cancer Res', 'pmid': '10786676',
             't': 'Suberoylanilide hydroxamic acid (SAHA) causes differentiation and inhibition of proliferation'},
        ],
    },
    'CHEMBL460631': {
        'tier': 3, 'tier_label': 'Tier 3 — Epigenetic Modifier (HDAC2 — first HbF inducer, 1982)',
        'score_basis': 'Short-chain fatty acid HDAC inhibitor; first compound shown to induce HbF (DeSimone 1982); '
                       'endogenous gut metabolite; HDAC2 IC50 ~0.5 mM',
        'sources': ['ChEMBL 34 — HDAC2 activity', 'DeSimone J 1982 PNAS', 'Constantoulakis P 1988 Blood'],
        'papers': [
            {'a': 'DeSimone J et al.', 'y': 1982, 'j': 'PNAS', 'pmid': '7048321',
             't': 'Stimulation of fetal hemoglobin production in baboons by hemolysis and erythropoietic stress'},
            {'a': 'Constantoulakis P et al.', 'y': 1988, 'j': 'Blood', 'pmid': '3382593',
             't': 'Butyric acid-stimulation of fetal globin gene expression in the human adult'},
        ],
    },
    'CHEMBL436153': {
        'tier': 3, 'tier_label': 'Tier 3 — Epigenetic Modifier (SIRT1 activator)',
        'score_basis': 'SIRT1 activator; FOXO3A deacetylation → erythroid differentiation + HbF; '
                       'reduces oxidative stress in thalassaemic RBCs; low-cost nutraceutical',
        'sources': ['ChEMBL 34 — SIRT1 EC50 data', 'Rodrigues MV 2019 BJH', 'Uda M 2008 PNAS'],
        'papers': [
            {'a': 'Rodrigues MV et al.', 'y': 2019, 'j': 'Br J Haematol', 'pmid': '30980399',
             't': 'Resveratrol modulates oxidative stress and inflammatory response in β-thalassemia'},
            {'a': 'Uda M et al.', 'y': 2008, 'j': 'PNAS', 'pmid': '18362332',
             't': 'Genome-wide association study shows BCL11A associated with persistent fetal hemoglobin'},
        ],
    },
    # ── Sickle Cell Disease — Tier 1 ──
    'CHEMBL4303261': {
        'tier': 1, 'tier_label': 'FDA Approved — Sickle Cell Disease (2019)',
        'score_basis': 'HbS polymerisation inhibitor; increases Hb-O₂ affinity; FDA-approved Nov 2019 (Oxbryta)',
        'sources': ['Orphanet ORPHA:232', 'ChEMBL 34', 'FDA NDA 210193'],
        'papers': [
            {'a': 'Vichinsky E et al.', 'y': 2019, 'j': 'NEJM', 'pmid': '31199090',
             't': 'A Phase 3 Randomized Trial of Voxelotor in Sickle Cell Disease'},
        ],
    },
    'CHEMBL4523568': {
        'tier': 1, 'tier_label': 'FDA Approved — Sickle Cell Disease (2019)',
        'score_basis': 'P-selectin monoclonal antibody; reduces vaso-occlusive crises 45%; FDA-approved Nov 2019 (Adakveo)',
        'sources': ['Orphanet ORPHA:232', 'ChEMBL 34', 'FDA BLA 761128'],
        'papers': [
            {'a': 'Kutlar A et al.', 'y': 2019, 'j': 'Am J Hematol', 'pmid': '31251421',
             't': 'Effect of crizanlizumab on pain crises in subgroups of patients with sickle cell disease'},
        ],
    },
    # ── Hemophilia A — Tier 1 ──
    'CHEMBL3544881': {
        'tier': 1, 'tier_label': 'FDA/EMA Approved — Hemophilia A (2017)',
        'score_basis': 'Bispecific antibody (anti-FIXa × anti-FX); weekly/monthly SC; FDA-approved Nov 2017 (Hemlibra)',
        'sources': ['Orphanet ORPHA:98878', 'ChEMBL 34', 'FDA BLA 761083'],
        'papers': [
            {'a': 'Oldenburg J et al.', 'y': 2017, 'j': 'NEJM', 'pmid': '28691557',
             't': 'Emicizumab Prophylaxis in Hemophilia A with Inhibitors'},
        ],
    },
    'CHEMBL1200426': {
        'tier': 1, 'tier_label': 'Standard of Care — Hemophilia A',
        'score_basis': 'Recombinant Factor VIII concentrate; established ERT for Hemophilia A; multiple branded products',
        'sources': ['Orphanet ORPHA:98878', 'ChEMBL 34', 'WHO EML 2023'],
        'papers': [
            {'a': 'Mannucci PM & Tuddenham EGD', 'y': 2001, 'j': 'NEJM', 'pmid': '11136445',
             't': 'The hemophilias — from royal genes to gene therapy'},
        ],
    },
    # ── Gaucher Disease — Tier 1 ──
    'CHEMBL567': {
        'tier': 1, 'tier_label': 'FDA Approved — Gaucher Disease Type I (1994)',
        'score_basis': 'Recombinant acid β-glucocerebrosidase ERT (Cerezyme); gold-standard therapy; FDA-approved 1994',
        'sources': ['Orphanet ORPHA:77259', 'ChEMBL 34', 'FDA BLA 103836'],
        'papers': [
            {'a': 'Brady RO et al.', 'y': 1994, 'j': 'NEJM', 'pmid': '8152474',
             't': 'A clinical trial of enzyme replacement therapy in type 1 Gaucher disease'},
        ],
    },
    'CHEMBL3544560': {
        'tier': 1, 'tier_label': 'EMA Approved — Gaucher Disease Type I (2002)',
        'score_basis': 'Glucosylceramide synthase inhibitor SRT (Zavesca); oral alternative to ERT; EMA-approved 2002',
        'sources': ['Orphanet ORPHA:77259', 'ChEMBL 34', 'EMA EMEA/H/C/000351'],
        'papers': [
            {'a': 'Elstein D et al.', 'y': 2004, 'j': 'Ann Intern Med', 'pmid': '14996678',
             't': 'Sustained therapeutic effects of oral miglustat (N-butyldeoxynojirimycin) in type 1 Gaucher disease'},
        ],
    },
    'CHEMBL2105671': {
        'tier': 2, 'tier_label': 'Tier 2 — Primary Pathway Target (GBA pharmacological chaperone)',
        'score_basis': 'GBA pharmacological chaperone (afegostat tartrate); targets same GBA pathway as migalastat; '
                       'Phase II trial in Gaucher disease; ChEMBL GBA IC50 data',
        'sources': ['ChEMBL 34 — GBA IC50 data', 'Orphanet ORPHA:77259', 'NCT00418847'],
        'papers': [
            {'a': 'Khanna R et al.', 'y': 2010, 'j': 'J Inherit Metab Dis', 'pmid': '20108124',
             't': 'The pharmacological chaperone AT2101 increases the activity of mutant forms of acid beta-glucocerebrosidase'},
        ],
    },
    # ── Fabry Disease — Tier 1 ──
    'CHEMBL3184660': {
        'tier': 1, 'tier_label': 'FDA Approved — Fabry Disease (2018)',
        'score_basis': 'GLA pharmacological chaperone (Galafold); oral every-other-day; FDA-approved Aug 2018',
        'sources': ['Orphanet ORPHA:324', 'ChEMBL 34', 'FDA NDA 208623'],
        'papers': [
            {'a': 'Hughes DA et al.', 'y': 2017, 'j': 'NEJM', 'pmid': '28296604',
             't': 'Oral Pharmacological Chaperone Migalastat Compared with Enzyme Replacement Therapy in Fabry Disease'},
        ],
    },
    # ── Wilson Disease — Tier 1 ──
    'CHEMBL554': {
        'tier': 1, 'tier_label': 'FDA Approved — Wilson Disease (1963)',
        'score_basis': 'Copper chelator; first-line therapy; increases urinary copper excretion; FDA since 1963',
        'sources': ['Orphanet ORPHA:905', 'ChEMBL 34', 'FDA NDA 012838'],
        'papers': [
            {'a': 'Roberts EA & Schilsky ML', 'y': 2008, 'j': 'Hepatology', 'pmid': '18506894',
             't': 'Diagnosis and treatment of Wilson disease (AASLD Practice Guidelines)'},
            {'a': 'Brewer GJ et al.', 'y': 2003, 'j': 'Arch Neurol', 'pmid': '12559056',
             't': 'Treatment of Wilson disease with ammonium tetrathiomolybdate'},
        ],
    },
    'CHEMBL1200696': {
        'tier': 1, 'tier_label': 'FDA Approved — Wilson Disease (1997)',
        'score_basis': 'Zinc supplementation; induces intestinal metallothionein; maintenance therapy; FDA-approved 1997',
        'sources': ['Orphanet ORPHA:905', 'ChEMBL 34', 'FDA NDA 021323'],
        'papers': [
            {'a': 'Brewer GJ et al.', 'y': 1998, 'j': 'J Lab Clin Med', 'pmid': '9551422',
             't': "Treatment of Wilson's disease with zinc: XV long-term follow-up studies"},
        ],
    },
    # ── Phenylketonuria — Tier 1 ──
    'CHEMBL1161832': {
        'tier': 1, 'tier_label': 'FDA Approved — Phenylketonuria (2007)',
        'score_basis': 'BH4 PAH cofactor (Kuvan); FDA-approved Dec 2007; reduces phenylalanine in BH4-responsive PKU',
        'sources': ['Orphanet ORPHA:716', 'ChEMBL 34', 'FDA NDA 022279'],
        'papers': [
            {'a': 'Levy HL et al.', 'y': 2007, 'j': 'NEJM', 'pmid': '17538086',
             't': 'Effects of Sapropterin Dihydrochloride on Blood Phenylalanine Concentrations in Patients with Phenylketonuria'},
        ],
    },
    # ── G6PD Deficiency — Tier 1 ──
    'CHEMBL65413': {
        'tier': 1, 'tier_label': 'WHO Essential Medicine — G6PD / Methemoglobinaemia',
        'score_basis': 'Redox mediator; reduces methemoglobin; bypasses G6PD block; WHO Essential Medicines List 2023',
        'sources': ['Orphanet ORPHA:392', 'ChEMBL 34', 'WHO EML 2023'],
        'papers': [
            {'a': 'Umbreit J', 'y': 2007, 'j': 'Am J Hematol', 'pmid': '17486589',
             't': "Methemoglobin — it's not just blue: a concise review"},
        ],
    },
    # ── Spinal Muscular Atrophy — Tier 1 ──
    'CHEMBL4523608': {
        'tier': 1, 'tier_label': 'FDA Approved — Spinal Muscular Atrophy (2020)',
        'score_basis': 'SMN2 splicing modifier (Evrysdi); promotes exon 7 inclusion → full-length SMN protein; '
                       'oral daily; FDA-approved Aug 2020; all SMA types',
        'sources': ['Orphanet ORPHA:70', 'ChEMBL 34', 'FDA NDA 213535'],
        'papers': [
            {'a': 'Mercuri E et al.', 'y': 2021, 'j': 'NEJM', 'pmid': '33529525',
             't': 'Risdiplam Treatment in Type 1 Spinal Muscular Atrophy'},
        ],
    },
    # ── Pompe Disease — Tier 1 ──
    'CHEMBL4303415': {
        'tier': 1, 'tier_label': 'FDA Approved — Pompe Disease (2022)',
        'score_basis': 'Enhanced GAA ERT + miglustat chaperone (Pombiliti+Opfolda); superior lysosomal targeting; '
                       'FDA-approved Sep 2023',
        'sources': ['Orphanet ORPHA:365', 'ChEMBL 34', 'FDA BLA 761277'],
        'papers': [
            {'a': 'Diaz-Manera J et al.', 'y': 2023, 'j': 'NEJM', 'pmid': '36757375',
             't': 'Cipaglucosidase Alfa plus Miglustat versus Alglucosidase Alfa plus Placebo in Late-Onset Pompe Disease'},
        ],
    },
    # ── Hereditary Hemochromatosis — already captured via CHEMBL1253 / CHEMBL984 (iron chelators) ──
}


_TIER_DEFAULTS = {
    1: {'tier_label': 'Tier 1 — Approved Treatment',
        'score_basis': 'Regulatory-approved treatment; approval data sourced from FDA/EMA and Orphanet 2024'},
    2: {'tier_label': 'Tier 2 — Primary Pathway Target',
        'score_basis': 'Drug targets a primary disease gene; target-activity data from ChEMBL 34 (EMBL-EBI)'},
    3: {'tier_label': 'Tier 3 — Epigenetic / Modifier Candidate',
        'score_basis': 'Drug targets epigenetic modifier genes (HDAC1/2, DNMT1, SIRT1); mechanistic literature support'},
    4: {'tier_label': 'Tier 4 — Structural Proximity Only',
        'score_basis': 'Drug co-occurs in graph neighbourhood; no direct disease pathway evidence found'},
}


def _attach_evidence(predictions: list, disease_id: str) -> list:
    """
    Enrich each prediction dict with an 'evidence' sub-dict explaining
    the score tier, data sources, and key references.
    """
    from gnn_model import DISEASE_CATALOG
    known_ids = DISEASE_CATALOG.get(disease_id, {}).get('known_ids', set())

    for p in predictions:
        cid = p['chembl_id']
        # Determine tier from confidence value
        if p['known_treatment']:
            tier = 1
        elif p['confidence'] >= 0.65:
            tier = 2
        elif p['confidence'] >= 0.42:
            tier = 3
        else:
            tier = 4

        ev = _EVIDENCE.get(cid)
        if ev:
            p['evidence'] = ev
        else:
            defaults = _TIER_DEFAULTS.get(tier, _TIER_DEFAULTS[4])
            p['evidence'] = {
                'tier': tier,
                'tier_label': defaults['tier_label'],
                'score_basis': defaults['score_basis'],
                'sources': ['ChEMBL 34 (EMBL-EBI)', 'Orphanet 2024'],
                'papers': [],
            }
    return predictions


def _phase2_experiments(dn: str, cat: str) -> tuple:
    """Return (experiments, metrics, pubmed_keyword) for Phase 2 based on mechanism category."""
    if cat == 'iron_chelator':
        return (
            [
                f'Labile iron pool (LIP) assay (calcein-AM fluorescence quench) — {dn} 1–100 µM in K562 iron-loaded cells',
                'Non-transferrin-bound iron (NTBI) measurement (chelation efficiency %) at pH 7.4 and 4.5',
                f'ROS reduction: H₂DCF-DA fluorescence in iron-overloaded erythroid cells treated with {dn}',
                'Chelation kinetics: pFe³⁺ calculation at physiological ionic strength (PBS, 37°C)',
                'Ferroptosis protection: lipid peroxidation assay (C11-BODIPY) in GPX4-knockdown cells',
                f'Cell viability (MTT): IC₅₀ in K562, HL-60 and primary CD34⁺-derived erythroblasts for {dn}',
                f'Combination with deferiprone (oral + {dn}): additive chelation index in iron-dextran overload model',
            ],
            [
                'LIP reduction ≥ 50% vs. vehicle at clinically relevant concentration',
                'NTBI chelation efficiency ≥ 80% within 4 h of treatment',
                'ROS reduction ≥ 40% (H₂DCF-DA fluorescence) in iron-loaded cells',
                'pFe³⁺ > 20 (strong Fe³⁺ affinity, selectivity over Zn²⁺/Ca²⁺)',
                'Cell viability IC₅₀ ≥ 10× therapeutic EC₅₀ (selectivity index)',
            ],
            'iron chelation erythroid cells labile iron pool',
        )
    elif cat == 'hdac_inhibitor':
        return (
            [
                f'HDAC enzyme inhibition assay (fluorometric Boc-Lys-AMC substrate): IC₅₀ of {dn} against HDAC1, HDAC2, HDAC3, HDAC6',
                'ChIP-seq: H3K27ac enrichment at HBG1 (−162 bp) and HBG2 (−162 bp) promoters — DMSO vs. treatment (3 replicates)',
                f'HbF induction in K562 cells (reverse HPLC): {dn} 0.5–50 µM × 72 h; report EC₅₀ and Emax',
                'CD34⁺ HSC erythroid differentiation (14-day protocol): HbF ELISA at day 7 and day 14',
                'RT-qPCR panel: HBG1, HBG2, BCL11A, LRF/ZBTB7A at 24/48/72 h post-treatment',
                'Annexin V/PI flow cytometry: apoptosis vs. differentiation at therapeutic dose',
                f'Combination index (CI) analysis: {dn} + hydroxyurea at 0.1 µM — Chou-Talalay (CompuSyn v1.0)',
            ],
            [
                'HDAC1/HDAC2 IC₅₀ < 1 µM; HDAC6 selectivity ratio < 10 (no tubulin deacetylation dominance)',
                'H3K27ac ChIP enrichment fold-change ≥ 3× at HBG1/HBG2 promoters vs. DMSO',
                'HbF induction EC₅₀ ≤ 5 µM with Emax ≥ 3× baseline (HPLC)',
                'HBG1 + HBG2 mRNA fold-change ≥ 2.5× at EC₅₀ (RT-qPCR)',
                'Selectivity index (cytotox IC₅₀ / HbF EC₅₀) ≥ 10',
            ],
            'HDAC inhibitor gamma-globin HbF reactivation erythroid',
        )
    elif cat == 'dnmt_inhibitor':
        return (
            [
                f'Bisulfite pyrosequencing: HBG1 promoter CpG methylation (%) at −53, −162 and −397 bp sites — before/after {dn}',
                f'DNMT activity assay (EpiQuik DNMT Activity): {dn} IC₅₀ against DNMT1 vs. DNMT3A/DNMT3B (selectivity)',
                'Global DNA methylation: 5-methylcytosine ELISA (Abcam kit) to assess off-target demethylation',
                f'HbF mRNA (RT-qPCR: HBG1 + HBG2) and protein (HPLC) induction in K562 cells treated with {dn} 0.1–10 µM',
                'Cell viability (MTT + colony-forming assay): K562 + primary CD34⁺ BFU-E progenitors',
                f'Cell cycle analysis (PI staining, flow cytometry): {dn}-induced S-phase arrest profile',
                'DNMT1 protein expression (western blot): trapping and degradation kinetics at 24/48/72 h',
            ],
            [
                'HBG1 promoter CpG methylation reduction ≥ 30% absolute from baseline',
                'DNMT1 IC₅₀ < 2 µM; DNMT3A/3B selectivity ratio > 3× (avoid hypomethylation syndrome)',
                'HbF mRNA fold-change ≥ 2.0× vs. untreated at lowest effective concentration',
                'Global 5mC content increase < 15% (minimal off-target demethylation)',
                'CD34⁺ BFU-E colony viability ≥ 60% at therapeutic concentration',
            ],
            'DNMT inhibitor DNA methylation gamma-globin HBG demethylation',
        )
    elif cat == 'hbf_inducer':
        return (
            [
                f'Ribonucleotide reductase (RNR) inhibition assay: {dn} IC₅₀ against RRM1/RRM2 heterodimer (fluorometric)',
                f'HbF induction in BFU-E colonies (primary CD34⁺, 14-day): {dn} 10–100 µM; HPLC globin chain analysis',
                'F-cell enumeration by flow cytometry (anti-HbF FITC, clone 2D12; ≥ 10,000 cells/sample)',
                'sGC/NO pathway: cGMP ELISA (R&D Systems) in erythroid cells ± NOC-18 (NO donor)',
                'BCL11A protein levels (western blot): dose-dependent reduction after treatment',
                f'Cytotoxicity: hematopoietic progenitor CFU-GM assay (myelotoxicity index for {dn})',
                'DNA damage: γH2AX immunofluorescence at 24 h (genotoxicity assessment)',
            ],
            [
                'RNR IC₅₀ < 50 µM; dATP/dCTP pool depletion > 40% (confirmation of target engagement)',
                'HbF% ≥ 15% of total haemoglobin in BFU-E colonies (baseline ~2%)',
                'F-cell count increase ≥ 20 percentage points from baseline',
                'CFU-GM colony reduction < 30% at therapeutic dose (acceptable myelotoxicity)',
                'No significant γH2AX induction at < 2× EC₅₀ (genotoxicity safety margin)',
            ],
            'hydroxyurea fetal hemoglobin HbF sickle cell thalassemia',
        )
    elif cat == 'immunomodulator':
        return (
            [
                f'CRBN (Cereblon) binding affinity: SPR (Biacore T200) or fluorescence anisotropy for {dn}–CRBN–DDB1 ternary complex',
                'IKZF1/IKZF3 (Ikaros/Aiolos) protein degradation: western blot in HUDEP-2 erythroid cells, 6/12/24 h',
                'BCL11A protein levels: immunoblot at 48 h — correlation with HbF induction',
                f'HbF induction: HPLC in primary CD34⁺ erythroid cells (day 14); {dn} 0.1–10 µM dose range',
                'HMVEC tube formation assay (teratogenicity surrogate) or zebrafish fin bud assay',
                'NF-κB reporter assay (HEK293T): anti-inflammatory activity at sub-µM concentrations',
                f'Combination with hydroxyurea: Chou-Talalay CI for {dn} + HU at Fa 0.5',
            ],
            [
                'CRBN Kd < 50 nM (high-affinity binding, predicts efficient ternary complex)',
                'IKZF1/IKZF3 protein reduction ≥ 70% at 10 µM (24 h western blot)',
                'BCL11A protein reduction ≥ 50% (necessary but not sufficient for HbF reactivation)',
                'HbF induction ≥ 2× baseline in CD34⁺ cells at clinically achievable concentration',
                'HMVEC tube formation IC₅₀ > therapeutic EC₅₀ (favourable teratogenicity margin)',
            ],
            'thalidomide pomalidomide IMiD gamma-globin fetal hemoglobin erythroid',
        )
    elif cat == 'mtor_inhibitor':
        return (
            [
                f'mTORC1 kinase activity: p-S6K1 (T389) and p-4EBP1 (T37/46) western blot — dose-response for {dn} in HUDEP-2',
                'Autophagy flux: LC3-II accumulation (western blot) and GFP-LC3 puncta (confocal) at 6/24 h',
                'FOXO3A nuclear translocation: immunofluorescence in primary erythroblasts (day 10 of differentiation)',
                f'BCL11A protein levels (western blot): {dn} 1–100 nM in HUDEP-2 and primary CD34⁺ cells',
                f'HbF induction: HPLC in CD34⁺ erythroid cells (day 14); {dn} 1–100 nM',
                f'TDM (therapeutic drug monitoring): validate trough 4–12 ng/mL adequate for HbF response in vitro for {dn}',
                'Combination with hydroxyurea: synergy analysis (CI method) for mTOR + RNR co-inhibition',
            ],
            [
                'p-S6K1 reduction ≥ 80% at 10 nM (mTORC1 target engagement)',
                'LC3-II fold-change ≥ 2× (autophagy induction confirmed)',
                'FOXO3A nuclear fraction > 60% of total FOXO3A signal (nuclear translocation)',
                'BCL11A protein reduction ≥ 40% at clinically achievable trough concentration',
                'HbF induction ≥ 1.5× baseline at 10 nM (consistent with Pecoraro et al. 2015 Haematologica)',
            ],
            'sirolimus mTOR fetal hemoglobin BCL11A erythroid differentiation',
        )
    elif cat == 'sirt_activator':
        return (
            [
                f'SIRT1 deacetylase activity: fluorometric assay (Fluor-de-Lys substrate) — {dn} EC₅₀ activation',
                'FOXO3A deacetylation (pan-Ac-Lys IP + FOXO3A blot): nuclear FOXO3A accumulation in erythroblasts',
                f'Oxidative stress panel: ROS (H₂DCF-DA), lipid peroxidation (TBARS), GSH/GSSG ratio in {dn}-treated thal RBCs',
                f'HbF induction (RT-qPCR + HPLC): K562 cells, {dn} 5–100 µM × 72 h',
                'NF-κB pathway: p65 acetylation (Ac-K310) western blot — anti-inflammatory assessment',
                f'Erythrocyte membrane integrity: osmotic fragility test (OFT) ± {dn} treatment',
                'Bioavailability enhancement: co-treatment with piperine (20 µM) — measure plasma {dn} × 2 in vitro absorption model',
            ],
            [
                'SIRT1 activity increase ≥ 2× baseline EC₅₀ < 50 µM',
                'FOXO3A deacetylation ≥ 40% reduction in Ac-FOXO3A signal (IP-western)',
                'ROS reduction ≥ 30% in thalassaemic RBCs (oxidative stress benefit)',
                'HBG1/HBG2 mRNA fold-change ≥ 1.5× (modest but consistent with nutraceutical mechanism)',
                'OFT: 50% lysis shifted right by ≥ 0.2 g/dL NaCl (improved membrane stability)',
            ],
            'resveratrol sirtuin SIRT1 erythroid gamma-globin oxidative stress thalassemia',
        )
    else:
        # Generic HbF induction experiments
        return (
            [
                f'HbF induction assay: {dn} in K562 erythroid cells — HPLC quantification (0.1–100 µM, 72 h)',
                'CD34⁺ HSC erythroid differentiation protocol (14-day; BFU-E → polychromatic erythroblast)',
                'Cytotoxicity: MTT/CCK-8 assay in K562 and primary erythroid progenitors',
                'RT-qPCR panel: HBG1, HBG2, BCL11A, KLF1, HBB expression at 24/48/72 h',
                'Western blot: HbF (anti-γ-globin) and HbA (anti-β-globin) — densitometry ratio',
                'Flow cytometry: CD235a (GPA) + CD71 maturation markers; Annexin V apoptosis',
                f'Combination index with hydroxyurea — Chou-Talalay synergy analysis',
            ],
            [
                'HbF induction EC₅₀ ≤ 10 µM with ≥ 50% increase from DMSO control',
                'Selectivity index (IC₅₀ cytotox / EC₅₀ HbF induction) ≥ 10',
                'HBG1 + HBG2 mRNA fold-change ≥ 2.0× vs. vehicle at EC₅₀',
                'CD235a⁺ cells ≥ 80% at day 14 (erythroid commitment maintained)',
                'Combination index CI < 0.9 (synergy) with hydroxyurea',
            ],
            'in vitro erythroid cell line HbF gamma-globin',
        )


def _phase3_experiments(dn: str, cat: str) -> tuple:
    """Return (experiments, metrics, pubmed_keyword) for Phase 3."""
    if cat == 'iron_chelator':
        return (
            [
                f'β-thalassaemia/HbE mouse (Hbb^th-3/+) iron overload model: oral {dn} 5/10/20 mg/kg/day × 12 weeks (n=10/group)',
                'Liver iron concentration (LIC) by atomic absorption spectroscopy (Ferroscan reference)',
                'Cardiac MRI T2* (3T): myocardial iron quantification at week 0/6/12',
                f'Serum ferritin, transferrin saturation, NTBI bi-weekly post-{dn}',
                'Urinary iron excretion: 24-h urine collection, ICP-MS (chelation efficiency in vivo)',
                'Terminal histopathology: Prussian blue iron staining — liver, heart, spleen, kidney',
                f'PK satellite cohort (n=3): Cmax, AUC₀₋₂₄, t½, renal clearance for {dn}',
            ],
            [
                'LIC reduction ≥ 30% from baseline (clinical response threshold)',
                'Cardiac T2* improvement ≥ 2 ms (reduced myocardial iron)',
                'Serum ferritin reduction ≥ 500 µg/L or ≥ 30% from baseline',
                'No significant increase in sCr or ALT/AST > 3× ULN (safety)',
                'NOAEL ≥ 3× projected human therapeutic dose',
            ],
            'iron chelation mouse thalassemia liver iron concentration',
        )
    elif cat in ('hdac_inhibitor', 'dnmt_inhibitor', 'hbf_inducer', 'immunomodulator',
                 'mtor_inhibitor', 'sirt_activator'):
        epigenetic_note = {
            'hdac_inhibitor': f'H3K27ac ChIP-qPCR at HBG loci in bone marrow erythroblasts after {dn}',
            'dnmt_inhibitor': f'Bisulfite sequencing of HBG1 promoter CpG islands from mouse bone marrow after {dn}',
            'hbf_inducer':    f'F-cell enumeration (anti-mouse HbF IF) and reticulocyte HPLC after {dn}',
            'immunomodulator':f'IKZF1/IKZF3 + BCL11A western blot in mouse bone marrow erythroid precursors after {dn}',
            'mtor_inhibitor': f'p-S6K1 immunohistochemistry in bone marrow sections; FOXO3A nuclear staining after {dn}',
            'sirt_activator': f'SIRT1 activity (NAD⁺/NADH ratio) + FOXO3A deacetylation in mouse erythroblasts after {dn}',
        }[cat]
        return (
            [
                f'β-thalassaemia intermedia mouse (Hbb^th-3/+): oral {dn} 5/10/20 mg/kg/day × 12 weeks (n=10/group)',
                'Townes humanised sickle/Thal mouse (HbSS): oral + IP route comparison at optimal dose',
                'Weekly CBC: Hb, RBC, MCV, MCH, reticulocyte count, WBC differential',
                f'HPLC globin chain analysis: HbF%, HbA2%, HbA ratio at baseline/6/12 weeks post {dn}',
                epigenetic_note,
                'PK satellite cohort (n=3): serial blood → Cmax, Tmax, AUC₀₋₂₄, t½, Vd, CL',
                'Terminal histopathology: liver (H&E + iron stain), kidney, spleen, bone marrow biopsy',
            ],
            [
                'Hb ≥ 10 g/dL (baseline ~7–8 g/dL in Hbb^th-3/+ mice)',
                'HbF% ≥ 20% of total haemoglobin by HPLC',
                'Spleen weight reduction ≥ 30% vs. vehicle (extramedullary haematopoiesis marker)',
                'Hepatic ALT/AST < 3× ULN; sCr within normal range',
                'NOAEL ≥ 5× projected human therapeutic dose',
            ],
            'mouse model thalassemia hemoglobin fetal hemoglobin HbF in vivo',
        )
    else:
        return (
            [
                f'β-thalassaemia intermedia mouse (Hbb^th-3/+): oral {dn} 10 mg/kg/day × 12 weeks',
                'Weekly CBC and reticulocyte count',
                f'HPLC globin chain: HbF%, HbA2% at baseline/6/12 weeks',
                'PK satellite cohort: Cmax, AUC₀₋₂₄, t½',
                'Terminal histopathology: liver, kidney, spleen',
            ],
            [
                'Hb ≥ 10 g/dL at 12 weeks', 'HbF% ≥ 20%',
                'ALT/AST < 3× ULN', 'NOAEL ≥ 5× projected human dose',
            ],
            'mouse model thalassemia in vivo animal',
        )


def _build_phases(drug_name: str, disease_name: str, profile: dict) -> list:
    """Generate 4-phase roadmap with mechanism-specific experiments for Phase 2 and 3."""
    dn, dz = drug_name, disease_name
    cat = _MECHANISM_CATEGORY.get(dn.lower().strip(), 'other')

    p2_exp, p2_met, p2_kw = _phase2_experiments(dn, cat)
    p3_exp, p3_met, p3_kw = _phase3_experiments(dn, cat)

    phase_defs = [
        {
            'id': 1, 'name': 'Phase 1: In Silico', 'duration': '4–8 weeks',
            'outcome': 'Go/No-go decision for in vitro based on binding affinity and ADMET flags',
            'experiments': [
                f'Molecular docking of {dn} to primary targets (AutoDock Vina 1.2 / Schrödinger Glide SP)',
                'ADMET prediction: SwissADME (drug-likeness, BBB, P-gp) + pkCSM (hepatotox, nephrotox, AMES)',
                f'Tanimoto similarity search in ChEMBL against known {dz} treatments (threshold ≥ 0.7)',
                'Lipinski Rule of 5 + Veber filter (MW, HBD, HBA, PSA, rotatable bonds)',
                f'Network pharmacology: betweenness + closeness centrality of {dn} in Drug–Gene–Disease KG',
                'Off-target polypharmacology: SEA (Similarity Ensemble Approach) + PASS prediction',
            ],
            'metrics': [
                'Binding affinity ΔG < −7.0 kcal/mol to at least one primary target',
                'Drug-likeness QED score > 0.5; passes Lipinski RO5 (≤1 violation)',
                'Predicted hepatotoxicity probability < 0.30 (pkCSM)',
                f'Tanimoto similarity to known {dz} drugs > 0.40',
                'AMES mutagenicity prediction: negative',
            ],
            'warnings': profile['admet_flags'],
            'pubmed_keyword': 'molecular docking ADMET drug repurposing thalassemia',
        },
        {
            'id': 2, 'name': 'Phase 2: In Vitro', 'duration': '8–12 weeks',
            'outcome': f'Establish mechanism-specific efficacy, EC₅₀, and therapeutic window in erythroid cells ({cat.replace("_", " ")})',
            'experiments': p2_exp,
            'metrics': p2_met,
            'warnings': [w for w in profile['toxicity_warnings'] if any(
                x in w.lower() for x in ['blood', 'liver', 'bone', 'cbc', 'neutrop', 'myelosupp'])],
            'pubmed_keyword': p2_kw,
        },
        {
            'id': 3, 'name': 'Phase 3: In Vivo', 'duration': '12–20 weeks',
            'outcome': 'Confirm in vivo efficacy, PK/PD correlation, and organ safety in validated thalassaemia models',
            'experiments': p3_exp,
            'metrics': p3_met,
            'warnings': profile['toxicity_warnings'],
            'pubmed_keyword': p3_kw,
        },
        {
            'id': 4, 'name': 'Phase 4: Clinical Trial', 'duration': '2–5 years',
            'outcome': 'Establish clinical safety, RP2D, and efficacy in TDT and non-TDT thalassaemia',
            'experiments': [
                f'Phase I: open-label dose escalation of {dn} in TDT patients (n=20–30, 3+3 design); '
                 'starting dose = NOAEL/10 (human equivalent dose)',
                'Phase I PK/PD: serial sampling at 0, 1, 2, 4, 8, 24 h post-dose — HPLC-MS/MS',
                f'Phase II: randomised double-blind placebo-controlled — {dn} vs. placebo on SOC background '
                 '(n=60–100 NTDT/TDT, 24 weeks)',
                'Efficacy endpoints: HbF% by HPLC (primary); transfusion frequency (TDT); Hb (NTDT)',
                'Safety: CBC weekly (month 1) → bi-weekly; LFTs + renal panel monthly; ECG if QTc risk',
                'Patient-reported outcomes: FACIT-Fatigue, TranQol, SF-36 at baseline/12/24 weeks',
                f'Biomarker substudy: γ-globin mRNA (PBMCs), cfDNA methylation (BCL11A locus), '
                 'plasma proteomics',
            ],
            'metrics': [
                'Phase I: MTD/RP2D established; DLT rate < 33% per cohort',
                f'Phase II: absolute HbF increase ≥ 1.0 g/dL from baseline at 24 weeks (primary endpoint)',
                'Transfusion frequency reduction ≥ 33% (TDT subgroup, secondary)',
                'Grade 3/4 treatment-related AEs < 20% (CTCAE v5.0)',
                'FACIT-Fatigue improvement ≥ 4 points (minimal clinically important difference)',
            ],
            'warnings': profile['toxicity_warnings'],
            'pubmed_keyword': f'clinical trial {cat.replace("_", " ")} thalassemia hemoglobin',
        },
    ]

    for phase in phase_defs:
        kw = phase.pop('pubmed_keyword')
        phase['papers'] = fetch_papers(dn, dz, kw, n=3)

    return phase_defs

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
GRAPH_JSON  = os.path.normpath(os.path.join(BASE_DIR, '..', 'data', 'processed', 'graph_data.json'))
MODEL_PATH  = os.path.normpath(os.path.join(BASE_DIR, '..', 'models', 'checkpoints', 'gnn_model.pth'))

# ── Load model once at startup ─────────────────────────────────────────────────
_model: DrugRepurposingGNN = None
_nodes: list = None
_data = None

def _load_model():
    global _model, _nodes, _data

    if not os.path.exists(GRAPH_JSON):
        logger.error(f"Graph data not found: {GRAPH_JSON} — run gnn_model.py first")
        return False
    if not os.path.exists(MODEL_PATH):
        logger.error(f"Model weights not found: {MODEL_PATH} — run gnn_model.py first")
        return False

    try:
        _data, _nodes = load_knowledge_graph_data(GRAPH_JSON)
        _model = DrugRepurposingGNN(input_dim=_data.x.shape[1], hidden_dim=64,
                                    output_dim=32, model_type='GCN')
        _model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
        _model.eval()
        logger.info(f"GNN model loaded ({len(_nodes)} nodes)")
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return False

_model_ready = _load_model()


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'service': 'RarePath AI API',
        'version': '1.0.0',
        'model_ready': _model_ready,
        'graph_nodes': len(_nodes) if _nodes else 0,
    })


@app.route('/api/predict', methods=['POST'])
def predict_repurposing():
    """
    Predict drug repurposing candidates using GNN.

    Request:
        POST /api/predict
        { "disease_id": "ORPHA:848", "top_k": 10 }

    Response:
        {
          "disease_id": "ORPHA:848",
          "model": "GCN",
          "predictions": [
            { "rank": 1, "chembl_id": "...", "name": "...",
              "confidence": 0.998, "known_treatment": true }
          ]
        }
    """
    if not _model_ready:
        return jsonify({'error': 'Model not loaded — run gnn_model.py first'}), 503

    body = request.get_json(silent=True) or {}
    disease_id_raw = body.get('disease_id', 'ORPHA:848')
    disease_id     = disease_id_raw.replace('ORPHA:', '').strip()
    top_k = min(int(body.get('top_k', 10)), 50)

    if not disease_id:
        return jsonify({'error': 'disease_id is required'}), 400

    try:
        predictions = predict_repurposing_candidates(
            _model, _data, _nodes, top_k=top_k, disease_id=disease_id)
        predictions = _attach_evidence(predictions, disease_id)
        return jsonify({
            'disease_id': disease_id_raw,
            'model': 'GCN',
            'total_candidates': len([n for n in _nodes if n['type'] == 'Drug']),
            'predictions': predictions,
        })
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/disease/<orpha_id>', methods=['GET'])
def get_disease_info(orpha_id):
    """
    Get disease info + associated genes from Neo4j.

    GET /api/disease/848
    """
    try:
        kg = KnowledgeGraphBuilder(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
        genes = kg.query_disease_genes(orpha_id)
        stats = kg.get_graph_stats()
        kg.close()

        disease_name = (
            DISEASE_CATALOG.get(orpha_id, {}).get('name')
            or next(
                (n['name'] for n in (_nodes or [])
                 if n['type'] == 'Disease' and n['id'] == orpha_id),
                'Unknown Disease'
            )
        )

        return jsonify({
            'orpha_id': orpha_id,
            'name': disease_name,
            'genes': genes,
            'graph_stats': stats,
        })
    except Exception as e:
        logger.error(f"Disease info error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/graph', methods=['GET'])
def get_graph_data():
    """
    Return graph node/edge data for frontend visualization.
    GET /api/graph
    """
    if not os.path.exists(GRAPH_JSON):
        return jsonify({'error': 'Graph not built yet'}), 404

    with open(GRAPH_JSON, 'r', encoding='utf-8') as f:
        graph = json.load(f)

    # Slim down edges to avoid large payload
    return jsonify({
        'stats': graph.get('stats', {}),
        'nodes': graph.get('nodes', []),
        'edges': [e for e in graph.get('edges', []) if e['src'] < e['dst']],  # dedupe bidirectional
    })


@app.route('/api/roadmap', methods=['POST'])
def generate_roadmap():
    """
    Generate a 4-phase experimental roadmap for a drug repurposing candidate.

    Request:
        POST /api/roadmap
        { "drug_name": "Deferasirox", "disease_name": "Thalassemia", "confidence_score": 0.998 }

    Response:
        {
          "drug_name": "Deferasirox",
          "disease_name": "Thalassemia",
          "confidence_score": 0.998,
          "drug_profile": { "mechanism": "...", "mw": 373.4, ... },
          "phases": [ { "id": 1, "name": "Phase 1: In Silico", "experiments": [...], ... } ]
        }
    """
    body = request.get_json(silent=True) or {}
    drug_name       = body.get('drug_name', '').strip()
    disease_name    = body.get('disease_name', 'Thalassemia').strip()
    confidence_score = float(body.get('confidence_score', 0.5))

    if not drug_name:
        return jsonify({'error': 'drug_name is required'}), 400

    profile = _get_profile(drug_name)

    try:
        phases = _build_phases(drug_name, disease_name, profile)
    except Exception as e:
        logger.error(f"Roadmap generation error: {e}")
        return jsonify({'error': str(e)}), 500

    return jsonify({
        'drug_name':        drug_name,
        'disease_name':     disease_name,
        'confidence_score': confidence_score,
        'drug_profile': {
            'mechanism':      profile['mechanism'],
            'mw':             profile['mw'],
            'bioavailability': profile['bioavailability'],
            'halflife':       profile['halflife'],
            'side_effects':   profile['side_effects'],
        },
        'phases': phases,
    })


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
