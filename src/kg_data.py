"""Curated small knowledge graph for respiratory-disease multi-hop QA.

The graph is deliberately small and self-contained (teaching/research use).
All facts are encoded as typed triples and should be treated as graph-internal
ground truth, not as clinical guidance.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Set, Tuple

# ---------------------------------------------------------------------------
# Entity dictionaries: id -> human-readable Chinese label
# ---------------------------------------------------------------------------
DISEASES = {
    "CAP": "社区获得性肺炎",
    "PTB": "肺结核",
    "Asthma": "支气管哮喘",
    "COPD": "慢性阻塞性肺疾病",
    "Bronchiectasis": "支气管扩张",
    "LungCancer": "肺癌",
    "PE": "肺栓塞",
    "IPF": "特发性肺纤维化",
    "AllergicRhinitis": "过敏性鼻炎",
    "AcuteBronchitis": "急性支气管炎",
    "OSA": "阻塞性睡眠呼吸暂停",
    "CF": "囊性纤维化",
}

SYMPTOMS = {
    "fever": "发热",
    "productive_cough": "咳痰",
    "dyspnea": "呼吸困难",
    "chest_pain": "胸痛",
    "fatigue": "乏力",
    "night_sweats": "盗汗",
    "weight_loss": "体重下降",
    "hemoptysis": "咯血",
    "chronic_cough": "慢性咳嗽",
    "wheezing": "喘息",
    "chest_tightness": "胸闷",
    "cough": "咳嗽",
    "sputum": "咳痰",
    "purulent_sputum": "脓痰",
    "sneezing": "打喷嚏",
    "rhinorrhea": "流清涕",
    "nasal_itch": "鼻痒",
    "congestion": "鼻塞",
    "chest_discomfort": "胸部不适",
    "snoring": "打鼾",
    "daytime_sleepiness": "日间嗜睡",
    "witnessed_apnea": "睡眠呼吸暂停",
    "insomnia": "失眠",
    "salty_sweat": "汗液咸味",
    "poor_weight_gain": "体重增长不良",
    "clubbing": "杵状指",
    "dry_cough": "干咳",
    "palpitations": "心悸",
}

COMPLICATIONS = {
    "pleural_effusion": "胸腔积液",
    "sepsis": "脓毒症",
    "respiratory_failure": "呼吸衰竭",
    "cor_pulmonale": "肺源性心脏病",
    "pulmonary_hypertension": "肺动脉高压",
    "pneumothorax": "气胸",
    "lung_abscess": "肺脓肿",
    "hemoptysis": "咯血",
    "status_asthmaticus": "哮喘持续状态",
    "metastasis": "远处转移",
    "superior_vena_cava_syndrome": "上腔静脉综合征",
    "shock": "休克",
    "asthma_exacerbation": "哮喘急性发作",
    "chronic_sinusitis": "慢性鼻窦炎",
    "sleep_apnea": "睡眠呼吸暂停",
    "hypertension": "高血压",
    "coronary_artery_disease": "冠心病",
    "stroke": "脑卒中",
    "bronchiectasis_exacerbation": "支气管扩张急性加重",
    "pancreatic_insufficiency": "胰腺功能不全",
    "lung_cancer_progression": "肺癌进展",
    "post_bronchitis_pneumonia": "支气管炎后肺炎",
}

DRUG_CLASSES = {
    "penicillin": "青霉素类",
    "macrolide": "大环内酯类",
    "cephalosporin": "头孢菌素类",
    "fluoroquinolone": "氟喹诺酮类",
    "antitubercular": "抗结核药",
    "saba": "短效β2受体激动剂",
    "corticosteroid": "糖皮质激素",
    "lama": "长效抗胆碱能药",
    "oxygen_therapy": "氧疗",
    "anticoagulant": "抗凝药",
    "antifibrotic": "抗纤维化药",
    "platinum_chemotherapy": "铂类化疗",
    "immunotherapy": "免疫治疗",
    "egfr_tki": "EGFR酪氨酸激酶抑制剂",
    "antihistamine": "抗组胺药",
    "leukotriene_antagonist": "白三烯受体拮抗剂",
    "loop_diuretic": "袢利尿剂",
    "pde5_inhibitor": "PDE5抑制剂",
    "endothelin_antagonist": "内皮素受体拮抗剂",
    "carbapenem": "碳青霉烯类",
    "vasopressor": "血管升压药",
    "antifibrinolytic": "抗纤溶药",
    "electrolyte": "电解质制剂",
    "antiplatelet": "抗血小板药",
    "statin": "他汀类",
    "thrombolytic": "溶栓药",
    "ccb": "钙通道阻滞剂",
    "thiazide": "噻嗪类利尿剂",
    "nitroimidazole": "硝基咪唑类",
    "mucolytic": "黏液溶解剂",
    "aminoglycoside": "氨基糖苷类",
    "cftr_modulator": "CFTR调节剂",
    "wakefulness_promoter": "促觉醒药",
    "enzyme_replacement": "酶替代治疗",
    "alk_inhibitor": "ALK抑制剂",
    "kras_inhibitor": "KRAS抑制剂",
}

# drug id -> (label, class id)
DRUGS = {
    "amoxicillin": ("阿莫西林", "penicillin"),
    "azithromycin": ("阿奇霉素", "macrolide"),
    "ceftriaxone": ("头孢曲松", "cephalosporin"),
    "amoxicillin_clavulanate": ("阿莫西林克拉维酸", "penicillin"),
    "ciprofloxacin": ("环丙沙星", "fluoroquinolone"),
    "isoniazid": ("异烟肼", "antitubercular"),
    "rifampicin": ("利福平", "antitubercular"),
    "pyrazinamide": ("吡嗪酰胺", "antitubercular"),
    "ethambutol": ("乙胺丁醇", "antitubercular"),
    "salbutamol": ("沙丁胺醇", "saba"),
    "budesonide": ("布地奈德", "corticosteroid"),
    "prednisone": ("泼尼松", "corticosteroid"),
    "tiotropium": ("噻托溴铵", "lama"),
    "oxygen": ("氧疗", "oxygen_therapy"),
    "heparin": ("肝素", "anticoagulant"),
    "warfarin": ("华法林", "anticoagulant"),
    "rivaroxaban": ("利伐沙班", "anticoagulant"),
    "pirfenidone": ("吡非尼酮", "antifibrotic"),
    "nintedanib": ("尼达尼布", "antifibrotic"),
    "cisplatin": ("顺铂", "platinum_chemotherapy"),
    "pembrolizumab": ("帕博利珠单抗", "immunotherapy"),
    "osimertinib": ("奥希替尼", "egfr_tki"),
    "gefitinib": ("吉非替尼", "egfr_tki"),
    "loratadine": ("氯雷他定", "antihistamine"),
    "budesonide_nasal": ("鼻用布地奈德", "corticosteroid"),
    "montelukast": ("孟鲁司特", "leukotriene_antagonist"),
    "furosemide": ("呋塞米", "loop_diuretic"),
    "sildenafil": ("西地那非", "pde5_inhibitor"),
    "bosentan": ("波生坦", "endothelin_antagonist"),
    "meropenem": ("美罗培南", "carbapenem"),
    "norepinephrine": ("去甲肾上腺素", "vasopressor"),
    "dexamethasone": ("地塞米松", "corticosteroid"),
    "tranexamic_acid": ("氨甲环酸", "antifibrinolytic"),
    "magnesium_sulfate": ("硫酸镁", "electrolyte"),
    "aspirin": ("阿司匹林", "antiplatelet"),
    "atorvastatin": ("阿托伐他汀", "statin"),
    "alteplase": ("阿替普酶", "thrombolytic"),
    "amlodipine": ("氨氯地平", "ccb"),
    "hydrochlorothiazide": ("氢氯噻嗪", "thiazide"),
    "metronidazole": ("甲硝唑", "nitroimidazole"),
    "dornase_alfa": ("阿法脱氧核糖核酸酶", "mucolytic"),
    "tobramycin": ("妥布霉素", "aminoglycoside"),
    "ivacaftor": ("伊伐卡托", "cftr_modulator"),
    "lumacaftor": ("卢马卡托", "cftr_modulator"),
    "modafinil": ("莫达非尼", "wakefulness_promoter"),
    "pancreatic_enzymes": ("胰酶替代剂", "enzyme_replacement"),
    "dextromethorphan": ("右美沙芬", "mucolytic"),
    "acetazolamide": ("乙酰唑胺", "thiazide"),
    "alpha1_antitrypsin": ("α1抗胰蛋白酶", "enzyme_replacement"),
    "crizotinib": ("克唑替尼", "alk_inhibitor"),
    "alectinib": ("阿来替尼", "alk_inhibitor"),
    "sotorasib": ("索托拉西布", "kras_inhibitor"),
}

GENES = {
    "EGFR": "表皮生长因子受体",
    "ALK": "间变性淋巴瘤激酶",
    "ROS1": "ROS1原癌基因",
    "KRAS": "KRAS原癌基因",
    "CFTR": "囊性纤维化跨膜传导调节因子",
    "SERPINA1": "α1抗胰蛋白酶基因",
}

RISK_FACTORS = {
    "smoking": "吸烟",
    "air_pollution": "空气污染",
    "occupational_dust": "职业粉尘",
    "diabetes": "糖尿病",
    "hiv": "HIV感染",
    "crowding": "居住拥挤",
    "allergy": "过敏体质",
    "family_history": "家族史",
    "obesity": "肥胖",
    "male_sex": "男性",
    "alcohol": "酗酒",
    "immobility": "长期制动",
    "surgery": "近期手术",
    "cancer": "恶性肿瘤",
    "pregnancy": "妊娠",
    "childhood_infection": "儿童期感染",
    "viral_infection": "病毒感染",
    "radon": "氡暴露",
    "age": "高龄",
    "premature_birth": "早产",
}

TESTS = {
    "chest_ct": "胸部CT",
    "sputum_culture": "痰培养",
    "blood_culture": "血培养",
    "sputum_smear": "痰涂片",
    "mantoux": "结核菌素试验",
    "spirometry": "肺功能检查",
    "peak_flow": "峰流速监测",
    "blood_gas": "血气分析",
    "biopsy": "组织活检",
    "pet_ct": "PET-CT",
    "d_dimer": "D-二聚体",
    "chest_cta": "CT肺动脉造影",
    "skin_prick": "皮肤点刺试验",
    "ige_test": "血清IgE",
    "chest_xray": "胸部X线",
    "physical_exam": "体格检查",
    "polysomnography": "多导睡眠监测",
    "sweat_chloride": "汗液氯离子检测",
    "genetic_test": "基因检测",
}

DEPARTMENTS = {
    "respiratory": "呼吸内科",
    "oncology": "肿瘤科",
    "infectious": "感染科",
    "emergency": "急诊科",
    "sleep": "睡眠医学科",
}

# disease -> config
DISEASE_CONFIG = {
    "CAP": dict(
        symptoms=["fever", "productive_cough", "dyspnea", "chest_pain", "fatigue"],
        complications=["pleural_effusion", "sepsis", "respiratory_failure"],
        first_line=["amoxicillin", "azithromycin"],
        alternative=["ceftriaxone", "amoxicillin_clavulanate"],
        risks=["smoking", "air_pollution", "diabetes"],
        tests=["chest_ct", "sputum_culture", "blood_culture"],
        department="respiratory",
        genes=[],
    ),
    "PTB": dict(
        symptoms=["fever", "night_sweats", "weight_loss", "hemoptysis", "chronic_cough"],
        complications=["pleural_effusion", "lung_abscess", "respiratory_failure"],
        first_line=["isoniazid", "rifampicin", "pyrazinamide", "ethambutol"],
        alternative=[],
        risks=["hiv", "diabetes", "crowding"],
        tests=["sputum_smear", "chest_ct", "mantoux"],
        department="infectious",
        genes=[],
    ),
    "Asthma": dict(
        symptoms=["wheezing", "dyspnea", "chest_tightness", "cough"],
        complications=["status_asthmaticus", "respiratory_failure", "pneumothorax"],
        first_line=["salbutamol", "budesonide"],
        alternative=["prednisone"],
        risks=["allergy", "family_history", "air_pollution"],
        tests=["spirometry", "peak_flow"],
        department="respiratory",
        genes=[],
    ),
    "COPD": dict(
        symptoms=["chronic_cough", "sputum", "dyspnea", "wheezing"],
        complications=["respiratory_failure", "cor_pulmonale", "pulmonary_hypertension", "pneumothorax"],
        first_line=["tiotropium", "salbutamol"],
        alternative=["budesonide", "oxygen"],
        risks=["smoking", "occupational_dust", "air_pollution"],
        tests=["spirometry", "chest_ct", "blood_gas"],
        department="respiratory",
        genes=["SERPINA1"],
    ),
    "Bronchiectasis": dict(
        symptoms=["chronic_cough", "purulent_sputum", "hemoptysis", "dyspnea"],
        complications=["hemoptysis", "respiratory_failure", "cor_pulmonale"],
        first_line=["amoxicillin_clavulanate", "ciprofloxacin"],
        alternative=["azithromycin"],
        risks=["childhood_infection", "smoking"],
        tests=["chest_ct", "sputum_culture"],
        department="respiratory",
        genes=[],
    ),
    "LungCancer": dict(
        symptoms=["hemoptysis", "weight_loss", "chronic_cough", "chest_pain", "dyspnea"],
        complications=["pleural_effusion", "metastasis", "superior_vena_cava_syndrome", "respiratory_failure"],
        first_line=["cisplatin", "pembrolizumab"],
        alternative=["osimertinib"],
        risks=["smoking", "radon", "occupational_dust"],
        tests=["chest_ct", "biopsy", "pet_ct"],
        department="oncology",
        genes=["EGFR", "ALK", "ROS1", "KRAS"],
    ),
    "PE": dict(
        symptoms=["dyspnea", "chest_pain", "hemoptysis", "palpitations"],
        complications=["respiratory_failure", "pulmonary_hypertension", "shock"],
        first_line=["heparin", "rivaroxaban"],
        alternative=["warfarin"],
        risks=["immobility", "surgery", "cancer", "pregnancy"],
        tests=["d_dimer", "chest_cta"],
        department="emergency",
        genes=[],
    ),
    "IPF": dict(
        symptoms=["dry_cough", "dyspnea", "fatigue", "clubbing"],
        complications=["respiratory_failure", "pulmonary_hypertension", "lung_cancer_progression"],
        first_line=["pirfenidone", "nintedanib"],
        alternative=["oxygen"],
        risks=["smoking", "family_history", "age"],
        tests=["chest_ct", "biopsy"],
        department="respiratory",
        genes=[],
    ),
    "AllergicRhinitis": dict(
        symptoms=["sneezing", "rhinorrhea", "nasal_itch", "congestion"],
        complications=["asthma_exacerbation", "chronic_sinusitis", "sleep_apnea"],
        first_line=["loratadine", "budesonide_nasal"],
        alternative=["montelukast"],
        risks=["allergy", "family_history"],
        tests=["skin_prick", "ige_test"],
        department="respiratory",
        genes=[],
    ),
    "AcuteBronchitis": dict(
        symptoms=["cough", "sputum", "chest_discomfort", "fever"],
        complications=["post_bronchitis_pneumonia", "respiratory_failure"],
        first_line=["dextromethorphan", "azithromycin"],
        alternative=["amoxicillin"],
        risks=["smoking", "viral_infection"],
        tests=["chest_xray", "physical_exam"],
        department="respiratory",
        genes=[],
    ),
    "OSA": dict(
        symptoms=["snoring", "daytime_sleepiness", "witnessed_apnea", "insomnia"],
        complications=["hypertension", "coronary_artery_disease", "stroke", "pulmonary_hypertension"],
        first_line=["modafinil"],
        alternative=["acetazolamide"],
        risks=["obesity", "male_sex", "alcohol"],
        tests=["polysomnography"],
        department="sleep",
        genes=[],
    ),
    "CF": dict(
        symptoms=["chronic_cough", "salty_sweat", "poor_weight_gain", "clubbing"],
        complications=["bronchiectasis_exacerbation", "respiratory_failure", "pancreatic_insufficiency"],
        first_line=["dornase_alfa", "tobramycin"],
        alternative=["ivacaftor"],
        risks=["family_history", "premature_birth"],
        tests=["sweat_chloride", "genetic_test"],
        department="respiratory",
        genes=["CFTR"],
    ),
}

# complication -> treating drugs
COMPLICATION_DRUGS = {
    "pleural_effusion": ["furosemide", "ceftriaxone"],
    "sepsis": ["meropenem", "norepinephrine"],
    "respiratory_failure": ["oxygen", "salbutamol", "prednisone"],
    "cor_pulmonale": ["furosemide", "oxygen", "sildenafil"],
    "pulmonary_hypertension": ["sildenafil", "bosentan", "oxygen"],
    "pneumothorax": ["oxygen"],
    "lung_abscess": ["amoxicillin_clavulanate", "metronidazole"],
    "hemoptysis": ["tranexamic_acid"],
    "status_asthmaticus": ["salbutamol", "prednisone", "magnesium_sulfate"],
    "metastasis": ["cisplatin", "osimertinib", "pembrolizumab"],
    "superior_vena_cava_syndrome": ["dexamethasone"],
    "shock": ["norepinephrine"],
    "asthma_exacerbation": ["salbutamol", "budesonide", "prednisone"],
    "chronic_sinusitis": ["amoxicillin_clavulanate"],
    "sleep_apnea": ["modafinil"],
    "hypertension": ["amlodipine", "hydrochlorothiazide"],
    "coronary_artery_disease": ["aspirin", "atorvastatin"],
    "stroke": ["alteplase", "aspirin"],
    "bronchiectasis_exacerbation": ["azithromycin", "amoxicillin_clavulanate"],
    "pancreatic_insufficiency": ["pancreatic_enzymes"],
    "lung_cancer_progression": ["cisplatin", "pembrolizumab"],
    "post_bronchitis_pneumonia": ["amoxicillin", "azithromycin"],
}

# gene -> targeted drugs
GENE_DRUGS = {
    "EGFR": ["osimertinib", "gefitinib"],
    "ALK": ["crizotinib", "alectinib"],
    "ROS1": ["crizotinib"],
    "KRAS": ["sotorasib"],
    "CFTR": ["ivacaftor", "lumacaftor"],
    "SERPINA1": ["alpha1_antitrypsin"],
}

CONTRAINDICATIONS = [
    ("aspirin", "Bronchiectasis"),
    ("warfarin", "Bronchiectasis"),
    ("pembrolizumab", "IPF"),
]

ENTITY_LABELS: Dict[str, str] = {}
ENTITY_TYPES: Dict[str, str] = {}
for _mapping, _type in [
    (DISEASES, "Disease"),
    (SYMPTOMS, "Symptom"),
    (COMPLICATIONS, "Complication"),
    (DRUGS, "Drug"),
    (DRUG_CLASSES, "DrugClass"),
    (GENES, "Gene"),
    (RISK_FACTORS, "RiskFactor"),
    (TESTS, "Test"),
    (DEPARTMENTS, "Department"),
]:
    for _k, _v in _mapping.items():
        _label = _v[0] if isinstance(_v, tuple) else _v
        ENTITY_LABELS[_k] = _label
        ENTITY_TYPES[_k] = _type

# ---------------------------------------------------------------------------
# Triple store
# ---------------------------------------------------------------------------
Triple = Tuple[str, str, str]


@dataclass
class KnowledgeGraph:
    triples: List[Triple]
    out_edges: Dict[str, List[Tuple[str, str]]]
    in_edges: Dict[str, List[Tuple[str, str]]]
    entity_type: Dict[str, str]
    labels: Dict[str, str]

    @classmethod
    def build(cls) -> "KnowledgeGraph":
        triples: List[Triple] = []

        def add(s: str, r: str, o: str) -> None:
            t = (s, r, o)
            if t not in triples:
                triples.append(t)

        for d, cfg in DISEASE_CONFIG.items():
            for s in cfg["symptoms"]:
                add(d, "has_symptom", s)
                add(s, "symptom_indicates", d)
            for c in cfg["complications"]:
                add(d, "has_complication", c)
                add(c, "complication_of", d)
            for drug in cfg["first_line"]:
                add(d, "first_line_drug", drug)
                add(drug, "first_line_for", d)
            for drug in cfg["alternative"]:
                add(d, "alternative_drug", drug)
                add(drug, "alternative_for", d)
            for r in cfg["risks"]:
                add(d, "risk_factor", r)
                add(r, "risk_factor_for", d)
            for t in cfg["tests"]:
                add(d, "diagnosed_by", t)
                add(t, "diagnoses", d)
            add(d, "department", cfg["department"])
            add(cfg["department"], "department_of", d)
            for g in cfg["genes"]:
                add(d, "target_gene", g)
                add(g, "associated_disease", d)

        for c, drugs in COMPLICATION_DRUGS.items():
            for drug in drugs:
                add(c, "treated_by", drug)
                add(drug, "treats_complication", c)
        for gene, drugs in GENE_DRUGS.items():
            for drug in drugs:
                add(gene, "targeted_by", drug)
                add(drug, "targets_gene", gene)
        for drug, (_, klass) in DRUGS.items():
            add(drug, "drug_class", klass)
            add(klass, "class_contains", drug)
        for drug, disease in CONTRAINDICATIONS:
            add(drug, "contraindicated_for", disease)

        out_edges: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        in_edges: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for s, r, o in triples:
            if (r, o) not in out_edges[s]:
                out_edges[s].append((r, o))
            if (r, s) not in in_edges[o]:
                in_edges[o].append((r, s))
        for k in out_edges:
            out_edges[k].sort()
        for k in in_edges:
            in_edges[k].sort()
        return cls(triples, dict(out_edges), dict(in_edges), ENTITY_TYPES, ENTITY_LABELS)

    def outgoing(self, entity: str) -> List[Tuple[str, str]]:
        return self.out_edges.get(entity, [])

    def incoming(self, entity: str) -> List[Tuple[str, str]]:
        return self.in_edges.get(entity, [])

    def type_of(self, entity: str) -> str:
        return self.entity_type.get(entity, "Unknown")

    def label(self, entity: str) -> str:
        return self.labels.get(entity, entity)

    def stats(self) -> Dict[str, int]:
        type_counts: Dict[str, int] = defaultdict(int)
        for e, t in self.entity_type.items():
            type_counts[t] += 1
        rel_counts: Dict[str, int] = defaultdict(int)
        for _, r, _ in self.triples:
            rel_counts[r] += 1
        return {
            "entities": len(self.entity_type),
            "triples": len(self.triples),
            "relations": len(rel_counts),
            "diseases": type_counts.get("Disease", 0),
            "symptoms": type_counts.get("Symptom", 0),
            "complications": type_counts.get("Complication", 0),
            "drugs": type_counts.get("Drug", 0),
            "drug_classes": type_counts.get("DrugClass", 0),
            "genes": type_counts.get("Gene", 0),
            "risk_factors": type_counts.get("RiskFactor", 0),
            "tests": type_counts.get("Test", 0),
        }

    def relation_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = defaultdict(int)
        for _, r, _ in self.triples:
            counts[r] += 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def build_kg() -> KnowledgeGraph:
    return KnowledgeGraph.build()


if __name__ == "__main__":
    kg = build_kg()
    print(kg.stats())
    print(kg.relation_counts())
