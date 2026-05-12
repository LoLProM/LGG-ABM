"""
XML Writer — Genera PhysiCell_settings.xml para un paciente virtual LGG-TMZ.

Toma un PhysiCellParams (ya convertido por mapper.py) y produce un XML
completo listo para ser leído por el ejecutable PhysiCell.

Estructura del XML generado:
  <PhysiCell_settings>
    <domain>           — tamaño del dominio 3D en µm
    <overall>          — tiempo total, dt de difusión/mecánica/fenotipo
    <microenvironment_setup>
      oxygen           — difusión de O₂ (heredado de cancer_immune)
      TMZ              — nuevo: difusión + decaimiento de temozolomida
      immunostimulatory_factor — señal para quimiotaxis CD8+
    <cell_definitions>
      lgg_sensitive    — cells con rho_1, tau, psi, kappa_S
      lgg_resistant    — cells con rho_2, resistentes a TMZ
      lgg_immune       — CD8+ con kill_rate, quimiotaxis
    <user_parameters>  — todos los parámetros del paciente
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from xml.dom import minidom

from physicell.mapper import PhysiCellParams, MINUTES_PER_DAY


# ── Utilidad de formato ───────────────────────────────────────────────────────

def _pretty_xml(root: ET.Element) -> str:
    """Serializa el árbol XML con indentación legible."""
    raw = ET.tostring(root, encoding="unicode")
    return minidom.parseString(raw).toprettyxml(indent="    ", encoding=None)


# ── Constructor principal ─────────────────────────────────────────────────────

def write_patient_xml(
    pc: PhysiCellParams,
    output_dir: str | Path,
    physicell_dir: str | Path | None = None,
) -> Path:
    """
    Genera PhysiCell_settings.xml para el paciente pc.

    Parameters
    ----------
    pc            : parámetros PhysiCell del paciente (de mapper.py)
    output_dir    : directorio donde guardar el XML generado
    physicell_dir : raíz de PhysiCell (para construir path de output de la sim)

    Returns
    -------
    Path al archivo XML generado.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    root = ET.Element("PhysiCell_settings", version="lgg-tmz-1.0")

    _add_domain(root, pc)
    _add_overall(root, pc)
    _add_parallel(root, omp_threads=4)
    _add_save(root, pc, output_dir)
    _add_options(root)
    _add_microenvironment(root, pc)
    _add_cell_definitions(root, pc)
    _add_user_parameters(root, pc)

    xml_path = output_dir / f"patient_{pc.patient_id:04d}_{pc.phenotype_label}.xml"
    with open(xml_path, "w") as fh:
        fh.write(_pretty_xml(root))

    print(f"  XML generado: {xml_path}")
    return xml_path


# ── Secciones del XML ─────────────────────────────────────────────────────────

def _add_domain(root: ET.Element, pc: PhysiCellParams) -> None:
    d = ET.SubElement(root, "domain")
    h = pc.domain_half_size
    # En modo 2D usamos z delgado (±10 µm) para reducir voxeles de 75³ a 75²
    z_half = 10.0 if pc.use_2D else h
    for tag, val in [("x_min", -h), ("x_max", h), ("y_min", -h), ("y_max", h),
                     ("z_min", -z_half), ("z_max", z_half),
                     ("dx", 20), ("dy", 20), ("dz", 20)]:
        ET.SubElement(d, tag).text = str(val)
    ET.SubElement(d, "use_2D").text = str(pc.use_2D).lower()


def _add_overall(root: ET.Element, pc: PhysiCellParams) -> None:
    t_end_min = pc.t_end_days * MINUTES_PER_DAY
    ov = ET.SubElement(root, "overall")
    ET.SubElement(ov, "max_time", units="min").text     = f"{t_end_min:.0f}"
    ET.SubElement(ov, "time_units").text                = "min"
    ET.SubElement(ov, "space_units").text               = "micron"
    ET.SubElement(ov, "dt_diffusion", units="min").text = "0.01"
    ET.SubElement(ov, "dt_mechanics", units="min").text = "0.1"
    ET.SubElement(ov, "dt_phenotype", units="min").text = "6"


def _add_parallel(root: ET.Element, omp_threads: int = 4) -> None:
    par = ET.SubElement(root, "parallel")
    ET.SubElement(par, "omp_num_threads").text = str(omp_threads)


def _add_save(root: ET.Element, pc: PhysiCellParams, output_dir: Path) -> None:
    save_dir = (output_dir / f"output_patient_{pc.patient_id:04d}").resolve()
    sv = ET.SubElement(root, "save")
    ET.SubElement(sv, "folder").text = str(save_dir)
    full = ET.SubElement(sv, "full_data")
    ET.SubElement(full, "interval", units="min").text = str(pc.save_interval_min)
    ET.SubElement(full, "enable").text = "true"
    svg = ET.SubElement(sv, "SVG")
    ET.SubElement(svg, "interval", units="min").text   = str(pc.save_interval_min)
    ET.SubElement(svg, "enable").text = "true"


def _add_options(root: ET.Element) -> None:
    opts = ET.SubElement(root, "options")
    ET.SubElement(opts, "legacy_random_points_on_sphere_in_divide").text = "false"
    ET.SubElement(opts, "virtual_wall_at_domain_edge").text = "true"
    ET.SubElement(opts, "disable_automated_spring_adhesions").text = "true"


def _add_microenvironment(root: ET.Element, pc: PhysiCellParams) -> None:
    """
    Define 3 sustratos:
      0 - oxygen                   (heredado cancer_immune, estándar cerebral)
      1 - TMZ                      (NUEVO: difusión + decaimiento de Delobel et al.)
      2 - immunostimulatory_factor (señal DAMPs para quimiotaxis CD8+)
    """
    me = ET.SubElement(root, "microenvironment_setup")

    # ── Oxígeno ──────────────────────────────────────────────────────────
    _add_substrate(me, name="oxygen", units="mmHg", sid=0,
                   D=100000.0, decay=0.1,
                   ic=38.0, dirichlet_val=38.0, dirichlet_enabled="true")

    # ── TMZ ──────────────────────────────────────────────────────────────
    # D_TMZ ≈ 500 µm²/min en cerebro (MW~194 Da, tejido denso)
    # decay_rate = lam/1440 — decaimiento farmacológico exacto del ODE
    _add_substrate(me, name="TMZ", units="dimensionless", sid=1,
                   D=pc.tmz_diffusion_coeff,
                   decay=pc.tmz_decay_rate,
                   ic=0.0, dirichlet_val=0.0, dirichlet_enabled="false")

    # ── Factor inmunoestimulador (DAMPs) ──────────────────────────────────
    _add_substrate(me, name="immunostimulatory_factor", units="dimensionless", sid=2,
                   D=1000.0, decay=0.016,
                   ic=0.0, dirichlet_val=0.0, dirichlet_enabled="false")

    opts = ET.SubElement(me, "options")
    ET.SubElement(opts, "calculate_gradients").text = "true"
    ET.SubElement(opts, "track_internalized_substrates_in_each_agent").text = "false"


def _add_substrate(
    parent: ET.Element,
    name: str, units: str, sid: int,
    D: float, decay: float,
    ic: float, dirichlet_val: float, dirichlet_enabled: str,
) -> None:
    var = ET.SubElement(parent, "variable", name=name, units=units, ID=str(sid))
    phys = ET.SubElement(var, "physical_parameter_set")
    ET.SubElement(phys, "diffusion_coefficient", units="micron^2/min").text = str(D)
    ET.SubElement(phys, "decay_rate", units="1/min").text = f"{decay:.6g}"
    ET.SubElement(var, "initial_condition", units=units).text = str(ic)
    ET.SubElement(var, "Dirichlet_boundary_condition",
                  units=units, enabled=dirichlet_enabled).text = str(dirichlet_val)


def _add_cell_definitions(root: ET.Element, pc: PhysiCellParams) -> None:
    """
    Define 3 fenotipos celulares:
      0 - lgg_sensitive  : células sensibles al TMZ
      1 - lgg_resistant  : células resistentes (post-persistencia)
      2 - lgg_immune     : linfocitos CD8+ con quimiotaxis
    """
    cdefs = ET.SubElement(root, "cell_definitions")
    _add_sensitive_cell(cdefs, pc)
    _add_resistant_cell(cdefs, pc)
    _add_immune_cell(cdefs, pc)


def _add_sensitive_cell(cdefs: ET.Element, pc: PhysiCellParams) -> None:
    cell = ET.SubElement(cdefs, "cell_definition", name="lgg_sensitive", ID="0")
    ph = ET.SubElement(cell, "phenotype")

    # Ciclo celular — live cycle (code 5)
    cyc = ET.SubElement(ph, "cycle", code="5", name="live")
    ptr = ET.SubElement(cyc, "phase_transition_rates", units="1/min")
    ET.SubElement(ptr, "rate", start_index="0", end_index="0",
                  fixed_duration="false").text = f"{pc.sensitive_cycle_rate:.6g}"

    # Muerte — apoptosis basal baja + aumentada por TMZ en C++
    death = ET.SubElement(ph, "death")
    apop = ET.SubElement(death, "model", code="100", name="apoptosis")
    ET.SubElement(apop, "death_rate", units="1/min").text = f"{pc.tmz_apoptosis_rate:.6g}"
    pd = ET.SubElement(apop, "phase_durations", units="min")
    ET.SubElement(pd, "duration", index="0", fixed_duration="true").text = "516"
    _add_apoptosis_parameters(apop)

    # Secreción: TMZ uptake + liberación de factor inmunoestimulador
    sec = ET.SubElement(ph, "secretion")
    _add_secretion_entry(sec, "oxygen",                  uptake=10.0)
    _add_secretion_entry(sec, "TMZ",                     uptake=pc.tmz_uptake_sensitive,
                         secretion_rate=0.0, target=0.0)
    _add_secretion_entry(sec, "immunostimulatory_factor",
                         secretion_rate=0.01, target=1.0, uptake=0.0)

    # Motilidad: células tumorales NO se mueven (LGG difuso)
    mot = ET.SubElement(ph, "motility")
    ET.SubElement(mot, "speed", units="micron/min").text = "0.1"
    ET.SubElement(mot, "persistence_time", units="min").text = "10"
    ET.SubElement(mot, "migration_bias", units="dimensionless").text = "0.5"
    mopts = ET.SubElement(mot, "options")
    ET.SubElement(mopts, "enabled").text = "false"

    # Custom data — parámetros accesibles desde C++
    cd = ET.SubElement(cell, "custom_data")
    _cdata(cd, "resistance_switch_rate", pc.resistance_switch_rate, "1/min")
    _cdata(cd, "immunosuppression_level", pc.immunosuppression_sigma, "dimensionless")
    _cdata(cd, "tmz_immune_suppression",  pc.tmz_immune_suppression,  "dimensionless")
    _cdata(cd, "cell_type_id",            0.0,                         "dimensionless")


def _add_resistant_cell(cdefs: ET.Element, pc: PhysiCellParams) -> None:
    # Hereda de lgg_sensitive pero con rho_2 y sin apoptosis por TMZ
    cell = ET.SubElement(cdefs, "cell_definition", name="lgg_resistant", ID="1",
                         parent_type="lgg_sensitive")
    ph = ET.SubElement(cell, "phenotype")

    cyc = ET.SubElement(ph, "cycle", code="5", name="live")
    ptr = ET.SubElement(cyc, "phase_transition_rates", units="1/min")
    ET.SubElement(ptr, "rate", start_index="0", end_index="0",
                  fixed_duration="false").text = f"{pc.resistant_cycle_rate:.6g}"

    death = ET.SubElement(ph, "death")
    apop = ET.SubElement(death, "model", code="100", name="apoptosis")
    # Resistentes: apoptosis por TMZ ~0 (fenotipo mesenquimal evasivo)
    ET.SubElement(apop, "death_rate", units="1/min").text = "1e-10"
    pd = ET.SubElement(apop, "phase_durations", units="min")
    ET.SubElement(pd, "duration", index="0", fixed_duration="true").text = "516"
    _add_apoptosis_parameters(apop)

    # Resistentes no consumen TMZ significativamente (MGMT+ activo)
    sec = ET.SubElement(ph, "secretion")
    _add_secretion_entry(sec, "oxygen",                  uptake=10.0)
    _add_secretion_entry(sec, "TMZ",                     uptake=1e-7)
    _add_secretion_entry(sec, "immunostimulatory_factor",
                         secretion_rate=0.001, target=1.0, uptake=0.0)

    cd = ET.SubElement(cell, "custom_data")
    _cdata(cd, "resistance_switch_rate",  0.0, "1/min")   # ya son resistentes
    _cdata(cd, "immunosuppression_level", pc.immunosuppression_sigma * 1.5, "dimensionless")
    _cdata(cd, "cell_type_id",            1.0, "dimensionless")


def _add_immune_cell(cdefs: ET.Element, pc: PhysiCellParams) -> None:
    cell = ET.SubElement(cdefs, "cell_definition", name="lgg_immune", ID="2",
                         parent_type="lgg_sensitive")
    ph = ET.SubElement(cell, "phenotype")

    # Ciclo: CD8+ no proliferan en el modelo (simplificación)
    cyc = ET.SubElement(ph, "cycle", code="5", name="live")
    ptr = ET.SubElement(cyc, "phase_transition_rates", units="1/min")
    ET.SubElement(ptr, "rate", start_index="0", end_index="0",
                  fixed_duration="false").text = "0.0"

    death = ET.SubElement(ph, "death")
    apop = ET.SubElement(death, "model", code="100", name="apoptosis")
    ET.SubElement(apop, "death_rate", units="1/min").text = f"{pc.cd8_death_rate:.6g}"
    pd = ET.SubElement(apop, "phase_durations", units="min")
    ET.SubElement(pd, "duration", index="0", fixed_duration="true").text = "516"
    _add_apoptosis_parameters(apop)

    # Motilidad: CD8+ se mueven activamente con quimiotaxis hacia factor inmuno
    mot = ET.SubElement(ph, "motility")
    ET.SubElement(mot, "speed",            units="micron/min").text    = f"{pc.cd8_migration_speed:.2f}"
    ET.SubElement(mot, "persistence_time", units="min").text           = "10"
    ET.SubElement(mot, "migration_bias",   units="dimensionless").text = "0.7"
    mopts = ET.SubElement(mot, "options")
    ET.SubElement(mopts, "enabled").text = "true"
    ET.SubElement(mopts, "use_2D").text  = str(pc.use_2D).lower()
    chemo = ET.SubElement(mopts, "chemotaxis")
    ET.SubElement(chemo, "enabled").text   = "true"
    ET.SubElement(chemo, "substrate").text = "immunostimulatory_factor"
    ET.SubElement(chemo, "direction").text = "1"

    # Sin secreción relevante
    sec = ET.SubElement(ph, "secretion")
    _add_secretion_entry(sec, "oxygen", uptake=1.0)
    _add_secretion_entry(sec, "TMZ",    uptake=0.0)
    _add_secretion_entry(sec, "immunostimulatory_factor", uptake=0.1)

    cd = ET.SubElement(cell, "custom_data")
    _cdata(cd, "kill_rate_sensitive",  pc.cd8_kill_rate_sensitive,  "1/min")
    _cdata(cd, "kill_rate_persistent", pc.cd8_kill_rate_persistent, "1/min")
    _cdata(cd, "kill_rate_resistant",  pc.cd8_kill_rate_resistant,  "1/min")
    _cdata(cd, "attachment_lifetime",  60.0, "min")
    _cdata(cd, "attachment_rate",      pc.cd8_kill_rate_sensitive * 3.0, "1/min")
    _cdata(cd, "cell_type_id",         2.0,  "dimensionless")


def _add_user_parameters(root: ET.Element, pc: PhysiCellParams) -> None:
    """
    Parámetros globales accesibles desde C++ vía parameters.doubles(...).
    Incluye todos los parámetros del paciente + configuración de la simulación.
    """
    up = ET.SubElement(root, "user_parameters")
    ET.SubElement(up, "random_seed",   type="int",    units="dimensionless").text = str(pc.patient_id)
    ET.SubElement(up, "patient_id",    type="int",    units="dimensionless").text = str(pc.patient_id)

    # Tumor
    ET.SubElement(up, "tumor_radius",  type="double", units="micron").text = f"{pc.tumor_radius_um:.1f}"
    ET.SubElement(up, "tumor_mean_immunogenicity",
                  type="double", units="dimensionless").text = f"{1.0 / max(pc.immunosuppression_sigma / 0.04, 0.1):.3f}"

    # Inmunidad
    ET.SubElement(up, "number_of_immune_cells",
                  type="int",    units="dimensionless").text = str(pc.n_immune_cells)
    ET.SubElement(up, "initial_min_immune_distance_from_tumor",
                  type="double", units="micron").text = "30"
    ET.SubElement(up, "thickness_of_immune_seeding_region",
                  type="double", units="micron").text = "75"
    ET.SubElement(up, "immune_activation_time",
                  type="double", units="min").text = "0"   # activar desde t=0

    # TMZ — protocolo
    ET.SubElement(up, "tmz_dose_magnitude",
                  type="double", units="dimensionless").text = f"{pc.tmz_dose_magnitude:.3f}"
    dose_str = ",".join(f"{t*MINUTES_PER_DAY:.1f}" for t in pc.dose_times_days)
    ET.SubElement(up, "tmz_dose_times_min",
                  type="string", units="min").text = dose_str if dose_str else "none"

    # Parámetros extra del paciente (para logging en C++)
    ET.SubElement(up, "ode_rho_1",   type="double", units="1/day").text = f"{pc.sensitive_cycle_rate * MINUTES_PER_DAY:.6g}"
    ET.SubElement(up, "ode_rho_2",   type="double", units="1/day").text = f"{pc.resistant_cycle_rate * MINUTES_PER_DAY:.6g}"
    ET.SubElement(up, "ode_psi",     type="double", units="1/day").text = f"{pc.tmz_uptake_sensitive * MINUTES_PER_DAY:.6g}"
    ET.SubElement(up, "ode_alpha_2", type="double", units="1/day").text = f"{pc.resistance_switch_rate * MINUTES_PER_DAY:.6g}"
    ET.SubElement(up, "ode_sigma",   type="double", units="dimensionless").text = f"{pc.immunosuppression_sigma:.4f}"
    ET.SubElement(up, "ode_gamma",   type="double", units="dimensionless").text = f"{pc.tmz_immune_suppression:.4f}"


# ── Utilidades internas ───────────────────────────────────────────────────────

def _add_apoptosis_parameters(apop: ET.Element) -> None:
    params = ET.SubElement(apop, "parameters")
    ET.SubElement(params, "unlysed_fluid_change_rate",     units="1/min").text = "0.05"
    ET.SubElement(params, "lysed_fluid_change_rate",       units="1/min").text = "0"
    ET.SubElement(params, "cytoplasmic_biomass_change_rate",units="1/min").text = "1.66667e-02"
    ET.SubElement(params, "nuclear_biomass_change_rate",   units="1/min").text = "5.83333e-03"
    ET.SubElement(params, "calcification_rate",            units="1/min").text = "0"
    ET.SubElement(params, "relative_rupture_volume",       units="dimensionless").text = "2.0"


def _add_secretion_entry(
    sec: ET.Element,
    substrate: str,
    secretion_rate: float = 0.0,
    target: float = 1.0,
    uptake: float = 0.0,
) -> None:
    sub = ET.SubElement(sec, "substrate", name=substrate)
    ET.SubElement(sub, "secretion_rate", units="1/min").text    = f"{secretion_rate:.6g}"
    ET.SubElement(sub, "secretion_target", units="substrate density").text = f"{target:.4g}"
    ET.SubElement(sub, "uptake_rate", units="1/min").text       = f"{uptake:.6g}"
    ET.SubElement(sub, "net_export_rate", units="total substrate/min").text = "0"


def _cdata(parent: ET.Element, name: str, value: float, units: str) -> None:
    ET.SubElement(parent, name, units=units).text = f"{value:.6g}"
