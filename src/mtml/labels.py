"""Metadados dos rótulos do MTSamples.

Separa tipos de documento de especialidades e fornece descrições curtas em
inglês (o corpus é em inglês) usadas nos prompts dos LLMs e nos critérios das
perguntas dos modelos de decisão.
"""
from __future__ import annotations

# Categorias do MTSamples que descrevem o TIPO de documento, não a especialidade.
DOCUMENT_TYPES: frozenset[str] = frozenset(
    {
        "Consult - History and Phy.",
        "Discharge Summary",
        "SOAP / Chart / Progress Notes",
        "Letters",
        "Office Notes",
        "Emergency Room Reports",
        "IME-QME-Work Comp etc.",
    }
)

# Categorias genéricas que costumam se sobrepor às especialidades específicas
# (um relatório cirúrgico de ortopedia aparece como Surgery e como Orthopedic).
GENERIC_SPECIALTIES: frozenset[str] = frozenset({"Surgery", "Radiology", "General Medicine"})

# Regra de curadoria de classe única C1 (reproduz 1.842 textos / 19 classes do
# pré-projeto): quando um texto tem mais de uma especialidade, descartam-se
# Surgery e Radiology; ficam os textos que terminam com exatamente uma.
C1_DROP_IF_MULTIPLE: frozenset[str] = frozenset({"Surgery", "Radiology"})
# C2 remove ainda as classes amplas General Medicine e Surgery.
C2_DROP_CLASSES: frozenset[str] = frozenset({"General Medicine", "Surgery"})

DESCRIPTIONS: dict[str, str] = {
    # especialidades
    "Allergy / Immunology": "allergies, asthma, immune system disorders",
    "Autopsy": "post-mortem examination and cause of death",
    "Bariatrics": "obesity treatment and weight-loss surgery such as gastric bypass or sleeve",
    "Cardiovascular / Pulmonary": "heart, blood vessels and lungs: cardiac catheterization, echocardiography, coronary disease, COPD, bronchoscopy",
    "Chiropractic": "chiropractic spinal manipulation and musculoskeletal adjustment",
    "Cosmetic / Plastic Surgery": "aesthetic and reconstructive plastic surgery: breast, face, skin flaps, liposuction",
    "Dentistry": "teeth, dental extraction, oral cavity procedures",
    "Dermatology": "skin, hair and nails: rashes, lesions, biopsies of skin",
    "Diets and Nutritions": "dietary counseling and nutritional assessment",
    "ENT - Otolaryngology": "ear, nose and throat: sinus, tonsils, larynx, hearing",
    "Endocrinology": "hormones and glands: diabetes, thyroid, adrenal, pituitary",
    "Gastroenterology": "digestive tract and liver: endoscopy, colonoscopy, EGD, bowel, gallbladder",
    "General Medicine": "general internal medicine and primary care visits covering several systems",
    "Hematology - Oncology": "blood disorders and cancer: chemotherapy, lymphoma, leukemia, tumors",
    "Hospice - Palliative Care": "end-of-life and palliative care",
    "Lab Medicine - Pathology": "laboratory and pathology reports, specimen analysis",
    "Nephrology": "kidneys: renal failure, dialysis, electrolytes",
    "Neurology": "brain and nerves without surgery: stroke, seizures, headache, EEG, EMG",
    "Neurosurgery": "surgery of the brain and spine: craniotomy, laminectomy, discectomy, spinal fusion",
    "Obstetrics / Gynecology": "pregnancy, delivery and female reproductive organs: cesarean section, hysterectomy",
    "Ophthalmology": "eyes: cataract, retina, glaucoma, eye surgery",
    "Orthopedic": "bones, joints and muscles: fractures, arthroplasty, arthroscopy, tendon repair",
    "Pain Management": "chronic pain treatment: epidural steroid injections, nerve blocks",
    "Pediatrics - Neonatal": "infants, children and newborns",
    "Physical Medicine - Rehab": "physical medicine and rehabilitation, functional recovery",
    "Podiatry": "foot and ankle care: bunions, hammertoes, foot surgery",
    "Psychiatry / Psychology": "mental health: depression, anxiety, psychiatric evaluation",
    "Radiology": "medical imaging reports: x-ray, CT, MRI, ultrasound, nuclear medicine",
    "Rheumatology": "autoimmune and inflammatory joint diseases: arthritis, lupus",
    "Sleep Medicine": "sleep disorders and polysomnography",
    "Speech - Language": "speech and language pathology, swallowing evaluation",
    "Surgery": "any surgical or operative procedure report",
    "Urology": "urinary tract and male reproductive organs: prostate, bladder, kidney stones, cystoscopy",
    # tipos de documento
    "Consult - History and Phy.": "consultation or history and physical examination document",
    "Discharge Summary": "hospital discharge summary document",
    "SOAP / Chart / Progress Notes": "SOAP, chart or progress note document",
    "Letters": "letter written to another physician or institution",
    "Office Notes": "office visit note document",
    "Emergency Room Reports": "emergency room report document",
    "IME-QME-Work Comp etc.": "independent medical evaluation or workers' compensation report",
}


def describe(label: str) -> str:
    return DESCRIPTIONS.get(label, label)


def is_document_type(label: str) -> bool:
    return label in DOCUMENT_TYPES
