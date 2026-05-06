"""
Cohort Module — LGG-ABM
=======================
Generación y análisis de cohortes virtuales de pacientes.

Cada "agente" es un paciente virtual caracterizado por un vector de
parámetros biológicos. Las reglas de comportamiento son los mecanismos
estadísticos (LHS + distribuciones) que generan esos vectores preservando
las propiedades de los datos reales (Delobel et al. 2023).

Uso típico:
    from cohort.generator import CohortGenerator
    from cohort.outcomes import classify_patient

    gen = CohortGenerator(n_patients=500, seed=42)
    cohort = gen.generate()
    # simular con run_cohort() en generator.py
    # analizar con analysis.py
"""

from .patient import VirtualPatient
from .generator import CohortGenerator
from .outcomes import classify_patient, ResponseOutcome

__all__ = ["VirtualPatient", "CohortGenerator", "classify_patient", "ResponseOutcome"]
