"""cif_setting: the setting of a CIF without symmetry operations, capital element symbols.
The same test file runs in a second kit."""
import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
ase = pytest.importorskip("ase")

KIT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("cif_setting_under_test", KIT / "cif_setting.py")
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)

CUBIC = (5.431, 5.431, 5.431, 90, 90, 90)
HEX = (4.759, 4.759, 12.99, 90, 90, 120)
RHOMB = (5.13, 5.13, 5.13, 55.3, 55.3, 55.3)
ORTHO = (6.0, 7.0, 8.0, 90, 90, 90)
MONO = (6.0, 7.0, 8.0, 90, 100, 90)


def cif_text(cell, header, atoms, typed=True, ops=None):
    a, b, c, al, be, ga = cell
    text = (f"data_t\n_cell_length_a {a}\n_cell_length_b {b}\n_cell_length_c {c}\n_cell_angle_alpha {al}\n"
            f"_cell_angle_beta {be}\n_cell_angle_gamma {ga}\n{header}\n")
    if ops:
        text += "loop_\n_space_group_symop_operation_xyz\n" + "".join(f"'{op}'\n" for op in ops)
    text += "loop_\n_atom_site_label\n" + ("_atom_site_type_symbol\n" if typed else "")
    text += "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n" + "".join(f"{row}\n" for row in atoms)
    return text


def read(tmp_path, text, **kw):
    path = tmp_path / "t.cif"
    path.write_text(text)
    return cs.read_cif(str(path), **kw)


def refusal(tmp_path, text):
    with pytest.raises(cs.CifRefused) as info:
        read(tmp_path, text)
    return str(info.value)


def op_strings(no, setting):
    from ase.spacegroup import Spacegroup
    rot, trans = Spacegroup(no, setting).get_op()
    names = []
    for r, t in zip(rot, trans):
        terms = []
        for i in range(3):
            s = "".join(("+" if v > 0 else "-") + "xyz"[j] for j, v in enumerate(r[i]) if v)
            terms.append(s.lstrip("+") + (f"{t[i]:+.10f}" if abs(t[i]) > 1e-9 else ""))
        names.append(",".join(terms))
    return names


def sorted_frac(atoms):
    frac = np.round(atoms.get_scaled_positions(wrap=True), 6) % 1.0
    return sorted(zip(atoms.get_chemical_symbols(), map(tuple, frac)))


SI = "Si1 Si 0.125 0.125 0.125"


@pytest.mark.parametrize("header,count", [
    ("_symmetry_space_group_name_H-M 'F d -3 m :2'", 8),
    ("_symmetry_space_group_name_H-M 'F d -3 m :1'\n_symmetry_Int_Tables_number 227", 16),
    ("_symmetry_space_group_name_H-M 'F d -3 m :2'\n_symmetry_Int_Tables_number 227", 8),
    ("_space_group_name_Hall '-F 4vw 2vw 3'\n_space_group_IT_number 227", 8),
    ("_space_group.IT_coordinate_system_code 2\n_space_group_IT_number 227", 8),
    ("_symmetry_space_group_setting 2\n_space_group_IT_number 227", 8),
])
def test_two_origin_group_reads_the_stated_setting(tmp_path, header, count):
    assert len(read(tmp_path, cif_text(CUBIC, header, [SI]))) == count


@pytest.mark.parametrize("header", [
    "_symmetry_space_group_name_H-M 'F d -3 m'",
    "_symmetry_Int_Tables_number 227",
    "_symmetry_space_group_name_H-M 'F d -3 m Z'\n_symmetry_Int_Tables_number 227",
])
def test_two_origin_group_without_a_setting_is_refused(tmp_path, header):
    text = refusal(tmp_path, cif_text(CUBIC, header, [SI]))
    assert "two origin choices" in text and ":2" in text and "symmetry operations" in text


def test_conflicting_statements_are_refused(tmp_path):
    header = "_symmetry_space_group_name_H-M 'F d -3 m :1'\n_space_group.IT_coordinate_system_code 2"
    assert "two different settings" in refusal(tmp_path, cif_text(CUBIC, header, [SI]))


def test_file_with_operations_is_read_as_before(tmp_path):
    from ase.io.cif import read_cif as ase_read_cif
    cases = [(227, 1, CUBIC, SI), (227, 2, CUBIC, SI), (167, 1, HEX, "O1 O 0.3064 0 0.25"),
             (167, 2, RHOMB, "O1 O 0.556 0.944 0.25"), (62, 1, ORTHO, "O1 O 0.1 0.25 0.2"),
             (14, 1, MONO, "O1 O 0.1 0.2 0.3"), (15, 2, MONO, "O1 O 0.1 0.2 0.3"), (225, 1, CUBIC, "O1 O 0.1 0 0")]
    for no, setting, cell, atom in cases:
        # a number that the operations contradict and no setting: ASE follows the operations
        text = cif_text(cell, f"_symmetry_Int_Tables_number {no}\n_symmetry_space_group_name_H-M 'F d -3 m :1'",
                        [atom], ops=op_strings(no, setting))
        path = tmp_path / f"ops{no}_{setting}.cif"
        path.write_text(text)
        expected = ase_read_cif(str(path), index=-1)
        got = cs.read_cif(str(path))
        assert got.get_chemical_symbols() == expected.get_chemical_symbols()
        assert np.array_equal(got.positions, expected.positions) and np.array_equal(got.cell[:], expected.cell[:])


@pytest.mark.parametrize("no,setting,cell,atom", [
    (227, 2, CUBIC, SI), (227, 1, CUBIC, "Si1 Si 0 0 0.05"), (167, 1, HEX, "O1 O 0.3064 0 0.25"),
    (167, 2, RHOMB, "O1 O 0.556 0.944 0.25"), (62, 1, ORTHO, "O1 O 0.1 0.25 0.2"),
    (14, 1, MONO, "O1 O 0.1 0.2 0.3"), (15, 1, MONO, "O1 O 0.1 0.2 0.3"), (60, 1, ORTHO, "O1 O 0.1 0.2 0.3"),
    (70, 2, ORTHO, "O1 O 0.1 0.2 0.3"), (48, 2, (5, 5, 5, 90, 90, 90), "O1 O 0.1 0.2 0.3"),
])
def test_file_without_operations_equals_the_same_file_with_them(tmp_path, no, setting, cell, atom):
    from ase.spacegroup import Spacegroup
    sym = Spacegroup(no, setting).symbol
    standard = {(227, 2): "F d -3 m :2", (227, 1): "F d -3 m :1", (167, 1): "R -3 c :H", (167, 2): "R -3 c :R",
                (70, 2): "F d d d :2", (48, 2): "P n n n :2"}.get((no, setting), sym)
    plain = read(tmp_path, cif_text(cell, f"_symmetry_Int_Tables_number {no}\n_symmetry_space_group_name_H-M '{standard}'", [atom]))
    listed = read(tmp_path, cif_text(cell, f"_symmetry_Int_Tables_number {no}", [atom], ops=op_strings(no, setting)))
    assert sorted_frac(plain) == sorted_frac(listed)


def test_r_group_cell_decides_or_the_file_is_refused(tmp_path):
    atoms = ["Al1 Al 0 0 0.3523", "O1 O 0.3064 0 0.25"]
    assert len(read(tmp_path, cif_text(HEX, "_space_group_IT_number 167", atoms))) == 30
    # ASE alone takes 'trigonal' for rhombohedral axes and builds 24 atoms from a hexagonal cell
    header = "_space_group_IT_number 167\n_space_group_crystal_system trigonal"
    assert len(read(tmp_path, cif_text(HEX, header, atoms))) == 30
    rh = ["Al1 Al 0.352 0.352 0.352", "O1 O 0.556 0.944 0.25"]
    assert len(read(tmp_path, cif_text(RHOMB, "_space_group_IT_number 167", rh))) == 10
    # the crystal system often names the lattice, not the axes: the cell decides
    for system in ("_symmetry_cell_setting rhombohedral", "_space_group_crystal_system rhombohedral"):
        for name in ("_space_group_IT_number 167", "_symmetry_space_group_name_H-M 'R -3 c :H'"):
            assert len(read(tmp_path, cif_text(HEX, f"{name}\n{system}", atoms))) == 30
    header = "_space_group_IT_number 167\n_symmetry_cell_setting hexagonal"
    assert len(read(tmp_path, cif_text(RHOMB, header, rh))) == 10
    odd = (4.759, 4.759, 4.759, 90, 90, 100)
    assert "hexagonal or with rhombohedral axes" in refusal(tmp_path, cif_text(odd, "_space_group_IT_number 167", atoms))
    assert "rhombohedral axes for space group 167" in refusal(
        tmp_path, cif_text(HEX, "_symmetry_space_group_name_H-M 'R -3 c :R'", atoms))
    # a symbol with :H and no number is read (ASE refuses it)
    assert len(read(tmp_path, cif_text(HEX, "_symmetry_space_group_name_H-M 'R -3 c :H'", atoms))) == 30


@pytest.mark.parametrize("header,part", [
    ("_symmetry_space_group_name_H-M 'P c m n'\n_space_group_IT_number 62", "another axis setting"),
    ("_symmetry_space_group_name_H-M 'P c m n'", "another axis setting"),
    ("_space_group_IT_number 62\n_space_group.IT_coordinate_system_code cab", "coordinate system code"),
    ("_symmetry_space_group_name_H-M 'P 1 1 21/b'\n_space_group_IT_number 14", "unique axis c"),
    ("_symmetry_space_group_name_H-M 'P 21/a'\n_space_group_IT_number 14", "another cell choice"),
])
def test_non_standard_axis_setting_is_refused(tmp_path, header, part):
    cell = ORTHO if "62" in header else MONO
    text = refusal(tmp_path, cif_text(cell, header, ["O1 O 0.1 0.25 0.2"]))
    assert part in text and "standard setting" in text and "symmetry operations" in text


@pytest.mark.parametrize("header", [
    "_symmetry_space_group_name_H-M 'P n m a'\n_space_group_IT_number 62",
    "_symmetry_space_group_name_H-M 'P n m a'",
    "_space_group_IT_number 62",
    "_space_group_IT_number 62\n_space_group.IT_coordinate_system_code abc",
    "_space_group_name_Hall '-P 2ac 2n'\n_space_group_IT_number 62",
])
def test_standard_orthorhombic_setting_is_read(tmp_path, header):
    assert len(read(tmp_path, cif_text(ORTHO, header, ["O1 O 0.1 0.25 0.2"]))) == 4


@pytest.mark.parametrize("header", [
    "_symmetry_space_group_name_H-M 'P 21/c'", "_symmetry_space_group_name_H-M 'P 1 21/c 1'\n_space_group_IT_number 14",
    "_space_group_IT_number 14", "_space_group.IT_coordinate_system_code b1\n_space_group_IT_number 14",
])
def test_standard_monoclinic_setting_is_read(tmp_path, header):
    assert len(read(tmp_path, cif_text(MONO, header, ["O1 O 0.1 0.2 0.3"]))) == 4


def test_monoclinic_cell_choice_two_is_read_by_its_symbol(tmp_path):
    atoms = ["O1 O 0.1 0.2 0.3"]
    listed = read(tmp_path, cif_text(MONO, "_symmetry_Int_Tables_number 15", atoms, ops=op_strings(15, 2)))
    named = read(tmp_path, cif_text(MONO, "_symmetry_space_group_name_H-M 'A 1 2/n 1'", atoms))
    assert sorted_frac(named) == sorted_frac(listed)


def test_hall_symbols_match_spglib():
    spglib = pytest.importorskip("spglib")
    bad = []
    for hall in range(1, 531):
        info = spglib.get_spacegroup_type(hall)
        db = spglib.get_symmetry_from_database(hall)
        want = {(tuple(int(x) for x in r.ravel()), tuple(int(x) % 12 for x in np.rint(t * 12)))
                for r, t in zip(db["rotations"], db["translations"])}
        if cs.hall_operations(info.hall_symbol) != want:
            bad.append(info.hall_symbol)
    assert not bad


def test_hall_symbol_that_is_not_one_is_refused_next_to_a_symbol(tmp_path):
    header = "_space_group_name_Hall 'not a symbol'\n_symmetry_space_group_name_H-M 'F d -3 m :2'"
    text = refusal(tmp_path, cif_text(CUBIC, header, [SI]))
    assert "'not a symbol'" in text and "cannot be read" in text and "symmetry operations" in text


def test_atom_count_is_checked_against_z_and_the_formula(tmp_path):
    header = "_symmetry_space_group_name_H-M 'P 1'\n_cell_formula_units_Z 2\n_chemical_formula_sum 'Si'"
    assert len(read(tmp_path, cif_text(CUBIC, header, ["Si1 Si 0 0 0", "Si2 Si 0.5 0.5 0.5"]))) == 2
    text = refusal(tmp_path, cif_text(CUBIC, header, ["Si1 Si 0 0 0"]))
    assert "Si 1" in text and "Si 2" in text and "symmetry operations" in text
    # a file that lists its operations is not checked against Z
    listed = cif_text(CUBIC, header, ["Si1 Si 0 0 0"], ops=["x,y,z"])
    assert len(read(tmp_path, listed)) == 1
    # partial occupancy is not checked
    path = tmp_path / "occ.cif"
    path.write_text(cif_text(CUBIC, header, ["Si1 Si 0 0 0 0.5"]).replace(
        "_atom_site_fract_z\n", "_atom_site_fract_z\n_atom_site_occupancy\n"))
    assert len(cs.read_cif(str(path))) == 1


@pytest.mark.parametrize("label", ["Ca", "O1", "OW", "Fe3+", "D", "H1A", "Cl", "O2-", "Si1", "Ti", "NO3"])
def test_common_labels_are_not_refused(tmp_path, label):
    read(tmp_path, cif_text(CUBIC, "_symmetry_space_group_name_H-M 'P 1'", [f"{label} {label} 0.1 0.2 0.3"]))
    if label[0] in "ABCDFHIKLMNOPSTUVWYZ" and label != "D":
        read(tmp_path, cif_text(CUBIC, "_symmetry_space_group_name_H-M 'P 1'", [f"{label} 0.1 0.2 0.3"], typed=False))


@pytest.mark.parametrize("label,ase_reads,element", [("SI", "S", "Si"), ("CA1", "C", "Ca"), ("FE1", "F", "Fe"),
                                                    ("CL", "C", "Cl"), ("TI", "T", "Ti"), ("NA+", "N", "Na")])
def test_capital_element_symbol_is_refused(tmp_path, label, ase_reads, element):
    text = refusal(tmp_path, cif_text(CUBIC, "_symmetry_space_group_name_H-M 'P 1'", [f"{label} {label} 0.1 0.2 0.3"]))
    assert f"'{label}'" in text and f"'{ase_reads}'" in text and f"('{element}')" in text


def test_label_only_file_is_refused_for_capitals_also_next_to_proper_symbols(tmp_path):
    header = "_symmetry_space_group_name_H-M 'P 1'"
    assert "'SI1'" in refusal(tmp_path, cif_text(CUBIC, header, ["SI1 0.1 0.2 0.3", "O1 0.5 0.5 0.5"], typed=False))
    mixed = ["Si1 0.1 0.2 0.3", "CA1 0.5 0.5 0.5", "OW 0.7 0.7 0.7"]
    assert "'CA1' can be the element 'C' or 'Ca'" in refusal(tmp_path, cif_text(CUBIC, header, mixed, typed=False))
    header += "\n_chemical_formula_sum 'C O Si'"
    assert len(read(tmp_path, cif_text(CUBIC, header, mixed, typed=False))) == 3


def test_capital_symbol_is_refused_in_a_file_with_operations_too(tmp_path):
    text = cif_text(CUBIC, "_symmetry_space_group_name_H-M 'P 1'", ["SI SI 0 0 0"], ops=["x,y,z"])
    assert "'Si'" in refusal(tmp_path, text)


def test_index_gives_one_structure_or_a_list(tmp_path):
    text = cif_text(CUBIC, "_symmetry_space_group_name_H-M 'P 1'", ["Si1 Si 0 0 0"])
    two = text + text.replace("data_t", "data_u")
    assert len(read(tmp_path, two, index=slice(None))) == 2 and len(read(tmp_path, two)) == 1


def test_kit_cif_files_read_like_ase(tmp_path):
    from ase.io.cif import read_cif as ase_read_cif
    files = sorted(list((KIT / "data").glob("*.cif")) + list((KIT / "examples").glob("*.cif")))
    assert files
    for path in files:
        expected, got = ase_read_cif(str(path), index=-1), cs.read_cif(str(path))
        assert got.get_chemical_symbols() == expected.get_chemical_symbols()
        assert np.array_equal(got.positions, expected.positions)


@pytest.mark.parametrize("labels,symbols,formula", [
    (["C1", "O1", "HO1"], ["C", "O", "H"], "C H O"), (["C1", "HF1"], ["C", "H"], "C H"),
    (["C1", "CO2"], ["C", "C"], "C"), (["P1", "OS1"], ["P", "O"], "O P")])
def test_label_only_file_with_a_formula_sum_that_fits_the_labels_is_read(tmp_path, labels, symbols, formula):
    header = f"_symmetry_space_group_name_H-M 'P 1'\n_chemical_formula_sum '{formula}'"
    atoms = [f"{label} {0.1 * (i + 1)} 0.2 0.3" for i, label in enumerate(labels)]
    assert read(tmp_path, cif_text(CUBIC, header, atoms, typed=False)).get_chemical_symbols() == symbols


def test_label_only_file_names_both_readings_when_nothing_decides(tmp_path):
    header = "_symmetry_space_group_name_H-M 'P 1'"
    text = refusal(tmp_path, cif_text(CUBIC, header, ["C1 0.1 0.2 0.3", "HO1 0.5 0.5 0.5"], typed=False))
    assert "'H' or 'Ho'" in text and "_atom_site_type_symbol" in text and "write element" not in text
    # a formula sum that names the other element does not decide for the labels
    header += "\n_chemical_formula_sum 'C Ho'"
    assert "formula sum names C Ho" in refusal(tmp_path, cif_text(CUBIC, header, ["C1 0.1 0.2 0.3", "HO1 0.5 0.5 0.5"],
                                                                 typed=False))


def test_label_only_file_with_operations_and_a_fitting_formula_is_read(tmp_path):
    header = "_symmetry_space_group_name_H-M 'P 1'\n_chemical_formula_sum 'C H O'"
    atoms = ["C1 0.1 0.2 0.3", "O1 0.5 0.5 0.5", "HO1 0.7 0.7 0.7"]
    assert len(read(tmp_path, cif_text(CUBIC, header, atoms, typed=False, ops=["x,y,z"]))) == 3


def test_deuterium_and_hydrogen_in_a_formula_sum_add_up(tmp_path):
    header = "_symmetry_space_group_name_H-M 'P 1'\n_cell_formula_units_Z 1\n_chemical_formula_sum 'D H O'"
    atoms = ["O1 O 0 0 0", "H1 H 0.2 0.2 0.2", "D1 D 0.4 0.4 0.4"]
    assert read(tmp_path, cif_text(CUBIC, header, atoms)).get_chemical_symbols() == ["O", "H", "H"]
    assert "H 2" in refusal(tmp_path, cif_text(CUBIC, header, atoms[:2] + ["H2 H 0.6 0.6 0.6"] + atoms[2:]))


@pytest.mark.parametrize("header", [
    "_symmetry_space_group_name_H-M 'P 21/c'", "_symmetry_space_group_name_H-M 'P 1 21/c 1'\n_space_group_IT_number 14",
    "_space_group_IT_number 14", "_symmetry_space_group_name_H-M 'C 2/c'"])
@pytest.mark.parametrize("cell", [(6.0, 7.0, 8.0, 90, 90, 99.2), (6.0, 7.0, 8.0, 99.2, 90, 90)])
def test_monoclinic_cell_of_another_unique_axis_is_refused(tmp_path, header, cell):
    text = refusal(tmp_path, cif_text(cell, header, ["O1 O 0.1 0.2 0.3"]))
    assert "unique axis b" in text and "symmetry operations" in text
    # the same file with its operations listed is read as before
    listed = cif_text(cell, "_space_group_IT_number 14", ["O1 O 0.1 0.2 0.3"], ops=op_strings(14, 1))
    assert len(read(tmp_path, listed)) == 4


@pytest.mark.parametrize("item", ["_symmetry_equiv_pos_as_xyz ?", "_space_group_symop_operation_xyz .",
                                  "loop_\n_symmetry_equiv_pos_as_xyz\n?"])
def test_placeholder_instead_of_operations_is_no_list(tmp_path, item):
    atoms = ["Na1 Na 0 0 0", "Cl1 Cl 0.5 0.5 0.5"]
    assert len(read(tmp_path, cif_text(CUBIC, f"_symmetry_Int_Tables_number 225\n{item}", atoms))) == 8
    assert len(read(tmp_path, cif_text(CUBIC, f"_symmetry_space_group_name_H-M 'F m -3 m'\n{item}", atoms))) == 8
    assert "two origin choices" in refusal(tmp_path, cif_text(CUBIC, f"_symmetry_Int_Tables_number 227\n{item}", [SI]))


def test_full_symbol_tag_is_read(tmp_path):
    header = "_space_group_name_H-M_full 'F d -3 m :2'"
    assert len(read(tmp_path, cif_text(CUBIC, header, [SI]))) == 8


@pytest.mark.parametrize("no", [3, 4, 5, 6, 10, 11, 12, 14, 15])
def test_plain_b_as_coordinate_system_code_names_the_unique_axis_only(tmp_path, no):
    atoms = ["O1 O 0.1 0.2 0.3"]
    plain = read(tmp_path, cif_text(MONO, f"_space_group_IT_number {no}", atoms))
    coded = read(tmp_path, cif_text(MONO, f"_space_group_IT_number {no}\n_space_group.IT_coordinate_system_code b", atoms))
    assert sorted_frac(coded) == sorted_frac(plain)


TWO_CHOICES = (5, 7, 8, 9, 12, 13, 14, 15)
SET_TWO = {"tag": "_space_group_IT_number {no}\n_symmetry_space_group_setting 2",
           "suffix": "_symmetry_space_group_name_H-M '{symbol} :2'",
           "suffix_b": "_symmetry_space_group_name_H-M '{symbol} :b2'",
           "code": "_space_group_IT_number {no}\n_space_group.IT_coordinate_system_code b2",
           "code_and_plain_b": "_space_group_IT_number {no}\n_symmetry_space_group_setting 2\n"
                               "_space_group.IT_coordinate_system_code b"}


@pytest.mark.parametrize("how", sorted(SET_TWO))
@pytest.mark.parametrize("no", TWO_CHOICES)
def test_monoclinic_cell_choice_two_is_honoured_when_stated(tmp_path, no, how):
    atoms = ["O1 O 0.1 0.2 0.3"]
    header = SET_TWO[how].format(no=no, symbol=cs._symbol_of(no, 2))
    listed = read(tmp_path, cif_text(MONO, f"_symmetry_Int_Tables_number {no}", atoms, ops=op_strings(no, 2)))
    got = read(tmp_path, cif_text(MONO, header, atoms))
    assert len(got) == len(listed) and sorted_frac(got) == sorted_frac(listed)
    if no in (14, 15):
        first = read(tmp_path, cif_text(MONO, f"_symmetry_Int_Tables_number {no}", atoms, ops=op_strings(no, 1)))
        assert sorted_frac(got) != sorted_frac(first)


def test_monoclinic_setting_two_of_ase_is_that_of_spglib():
    spglib = pytest.importorskip("spglib")
    seen = set()
    for hall in range(1, 531):
        info = spglib.get_spacegroup_type(hall)
        if info.number in TWO_CHOICES and info.choice == "b2":
            db = spglib.get_symmetry_from_database(hall)
            want = {(tuple(int(x) for x in r.ravel()), tuple(int(x) % 12 for x in np.rint(t * 12)))
                    for r, t in zip(db["rotations"], db["translations"])}
            assert cs._ase_ops(info.number, 2) == want
            seen.add(info.number)
    assert seen == set(TWO_CHOICES)


@pytest.mark.parametrize("header,part", [
    ("_space_group_IT_number 14\n_symmetry_space_group_setting 3", "'3'"),
    ("_space_group_IT_number 14\n_space_group.IT_coordinate_system_code b3", "'b3'"),
    ("_symmetry_space_group_name_H-M 'P 21/c :b3'", "'b3'"),
    ("_symmetry_space_group_name_H-M 'P 21/c :c1'", "'c1'"),
    ("_space_group_IT_number 4\n_symmetry_space_group_setting 2", "'2'"),
    ("_space_group_IT_number 4\n_symmetry_space_group_setting 3", "'3'"),
    ("_symmetry_space_group_name_H-M 'P 21 :2'", "'2'"),
    ("_space_group_IT_number 14\n_symmetry_space_group_setting banana", "'banana'")])
def test_monoclinic_setting_that_ase_does_not_have_is_refused(tmp_path, header, part):
    text = refusal(tmp_path, cif_text(MONO, header, ["O1 O 0.1 0.2 0.3"]))
    assert part in text and "symmetry operations" in text


@pytest.mark.parametrize("header", [
    "_symmetry_space_group_name_H-M 'P 21/c'\n_symmetry_space_group_setting 2",
    "_symmetry_space_group_name_H-M 'P 21/n'\n_symmetry_space_group_setting 1",
    "_symmetry_space_group_name_H-M 'P 21/c :2'",
    "_space_group_IT_number 14\n_symmetry_space_group_setting 2\n_space_group.IT_coordinate_system_code b1",
    "_space_group_IT_number 15\n_symmetry_space_group_name_H-M 'A 1 2/n 1'\n_symmetry_space_group_setting 1"])
def test_contradicting_monoclinic_statements_are_refused(tmp_path, header):
    assert "two different settings" in refusal(tmp_path, cif_text(MONO, header, ["O1 O 0.1 0.2 0.3"]))


@pytest.mark.parametrize("header,cell,atom", [
    ("_symmetry_space_group_name_H-M 'P n m a'\n_symmetry_space_group_setting 2", ORTHO, "O1 O 0.1 0.2 0.3"),
    ("_space_group_IT_number 62\n_symmetry_space_group_setting 2", ORTHO, "O1 O 0.1 0.2 0.3"),
    ("_symmetry_space_group_name_H-M 'F m -3 m'\n_symmetry_space_group_setting 2", CUBIC, "Na1 Na 0 0 0"),
    ("_symmetry_space_group_name_H-M 'P 1'\n_symmetry_space_group_setting 2", MONO, "O1 O 0.1 0.2 0.3"),
    ("_symmetry_space_group_name_H-M 'F d -3 m :2'\n_symmetry_space_group_setting 3", CUBIC, SI)])
def test_a_stated_setting_that_the_group_does_not_have_is_refused(tmp_path, header, cell, atom):
    assert "does not have" in refusal(tmp_path, cif_text(cell, header, [atom]))


def test_a_stated_first_setting_of_a_group_with_one_setting_is_read(tmp_path):
    header = "_symmetry_space_group_name_H-M 'P n m a'\n_symmetry_space_group_setting 1"
    assert len(read(tmp_path, cif_text(ORTHO, header, ["O1 O 0.1 0.2 0.3"]))) == 8


@pytest.mark.parametrize("hall,setting,extra,ok", [
    ("-P 2yn", 2, "", True), ("-P 2ybc", 1, "", True), ("-P 2yn", 2, "\n_symmetry_space_group_setting 2", True),
    ("-P 2yn", 2, "\n_symmetry_space_group_setting 1", False),
    ("-P 2ybc", 1, "\n_space_group.IT_coordinate_system_code b2", False)])
def test_hall_only_file_is_checked_against_its_other_statements(tmp_path, hall, setting, extra, ok):
    atoms = ["O1 O 0.1 0.2 0.3"]
    header = f"_space_group_name_Hall '{hall}'{extra}"
    if ok:
        listed = read(tmp_path, cif_text(MONO, "_symmetry_Int_Tables_number 14", atoms, ops=op_strings(14, setting)))
        assert sorted_frac(read(tmp_path, cif_text(MONO, header, atoms))) == sorted_frac(listed)
    else:
        assert "two different settings" in refusal(tmp_path, cif_text(MONO, header, atoms))


@pytest.mark.parametrize("hall", ["P 2x", "B 2 c2", "-P 2xn", "not a symbol", "P 7"])
def test_file_with_only_a_hall_symbol_that_matches_no_setting_of_ase_is_refused(tmp_path, hall):
    text = refusal(tmp_path, cif_text(MONO, f"_space_group_name_Hall '{hall}'", ["O1 O 0.1 0.2 0.3"]))
    assert f"'{hall}'" in text and "symmetry operations" in text


def test_hall_symbol_that_cannot_be_read_is_refused_next_to_other_statements(tmp_path):
    atoms = ["O1 O 0.1 0.2 0.3"]
    for hall in ("not a symbol", "-P 2yq", "-P 2ybc (x-z,y)"):
        for other in ("_symmetry_space_group_name_H-M 'P 21/c'", "_space_group_IT_number 14",
                      "_space_group_IT_number 14\n_symmetry_space_group_name_H-M 'P 21/c'"):
            text = refusal(tmp_path, cif_text(MONO, f"_space_group_name_Hall '{hall}'\n{other}", atoms))
            assert f"'{hall}'" in text and "cannot be read" in text


@pytest.mark.parametrize("labels,formula,fits", [
    (["NA1", "Cl1"], "Cl Na", False), (["NA1", "Cl1"], "Cl N", True), (["CA1", "Si1"], "Ca Si", False),
    (["CA1", "Si1"], "C Si", True), (["CA1", "Si1"], None, False), (["Na1", "CL1"], None, False)])
def test_label_only_file_with_a_proper_label_still_has_to_fit_its_formula_sum(tmp_path, labels, formula, fits):
    header = "_symmetry_space_group_name_H-M 'P 1'" + (f"\n_chemical_formula_sum '{formula}'" if formula else "")
    atoms = [f"{label} {0.2 * (i + 1)} 0.3 0.4" for i, label in enumerate(labels)]
    text = cif_text(CUBIC, header, atoms, typed=False)
    if fits:
        assert len(read(tmp_path, text)) == 2
    else:
        text = refusal(tmp_path, text)
        assert "can be the element" in text
        assert (f"formula sum names {formula}" if formula else "no formula sum that decides") in text


ATOM = "O1 O 0.1 0.2 0.3"


@pytest.mark.parametrize("no,symbol", [
    (123, "C 4/m m m"), (2, "C -1"), (1, "A 1"), (97, "F 4 2 2"), (115, "C -4 2 m"), (117, "C -4 2 b"),
    (18, "P 21212(a)"), (47, "P n m a"), (225, "P m -3 m"), (166, "P n m a"), (62, "garbage"), (14, "P n m a"),
    (227, "F d -3 m :9"), (123, "P 4/m m m :2"), (150, "P 3 1 2")])
def test_symbol_that_is_no_name_of_the_numbered_group_is_refused(tmp_path, no, symbol):
    header = f"_space_group_IT_number {no}\n_symmetry_space_group_name_H-M '{symbol}'"
    text = refusal(tmp_path, cif_text(CUBIC, header, [ATOM]))
    assert f"'{symbol}'" in text and "symmetry operations" in text


@pytest.mark.parametrize("tag", ["_symmetry_space_group_name_H-M", "_space_group_name_H-M_alt",
                                 "_space_group_name_H-M_full", "_space_group.name_H-M_alt"])
@pytest.mark.parametrize("symbol", ["C 4/m m m", "garbage", "P 1 1 21/b", "P 21/a"])
def test_symbol_without_a_number_that_names_no_group_is_refused(tmp_path, tag, symbol):
    text = refusal(tmp_path, cif_text(MONO, f"{tag} '{symbol}'", [ATOM]))
    assert f"'{symbol}'" in text and "symmetry operations" in text


@pytest.mark.parametrize("no,symbol,cell", [
    (62, "P 21/n 21/m 21/a", ORTHO), (47, "P 2/m 2/m 2/m", ORTHO), (225, "F 4/m -3 2/m", CUBIC),
    (194, "P 63/m 2/m 2/c", HEX), (64, "C 2/m 2/c 21/e", ORTHO), (64, "C m c e", ORTHO), (200, "P 2/m -3", CUBIC),
    (167, "R -3 2/c :H", HEX), (167, "H -3 c", HEX), (167, "H-3c", HEX), (141, "I 41/a 2/m 2/d :1", (5, 5, 8, 90, 90, 90)),
    (227, "f d -3 m :1", CUBIC), (225, "F m 3 m", CUBIC), (221, "P m 3 m", CUBIC), (14, "P 1 21/c 1", MONO), (14, "P 2_1/c", MONO)])
def test_full_and_old_spellings_of_a_symbol_are_read(tmp_path, no, symbol, cell):
    plain = read(tmp_path, cif_text(cell, f"_space_group_IT_number {no}\n"
                                          f"{'_symmetry_space_group_setting 1' if no in (141, 227) else ''}", [ATOM]))
    for header in (f"_space_group_IT_number {no}\n_symmetry_space_group_name_H-M '{symbol}'",
                   f"_symmetry_space_group_name_H-M '{symbol}'"):
        got = read(tmp_path, cif_text(cell, header, [ATOM]))
        assert sorted_frac(got) == sorted_frac(plain)


def test_an_r_group_symbol_with_the_lattice_letter_h_names_hexagonal_axes(tmp_path):
    atoms = ["Al1 Al 0 0 0.3523", "O1 O 0.3064 0 0.25"]
    assert len(read(tmp_path, cif_text(HEX, "_symmetry_space_group_name_H-M 'H -3 c'", atoms))) == 30
    assert "hexagonal axes for space group 167" in refusal(
        tmp_path, cif_text(RHOMB, "_symmetry_space_group_name_H-M 'H -3 c'", ["Al1 Al 0.352 0.352 0.352"]))


@pytest.mark.parametrize("header", [
    "_symmetry_space_group_name_H-M 'C m m b'", "_space_group_IT_number 67\n_symmetry_space_group_name_H-M 'C m m b'",
    "_symmetry_space_group_name_H-M 'C c c b :2'", "_space_group_IT_number 68\n_symmetry_space_group_name_H-M 'C c c b :2'",
    "_space_group_IT_number 68\n_symmetry_space_group_name_H-M 'C c c b'\n_symmetry_space_group_setting 2"])
def test_ba_c_names_of_the_groups_67_and_68_are_refused(tmp_path, header):
    # their atom positions are not those of the standard setting (up to 0.8 A in this cell)
    text = refusal(tmp_path, cif_text(ORTHO, header, [ATOM]))
    assert "another axis setting" in text and "symmetry operations" in text


def test_ba_c_name_of_group_68_with_origin_choice_one_is_that_of_the_standard_axes(tmp_path):
    same = read(tmp_path, cif_text(ORTHO, "_symmetry_space_group_name_H-M 'C c c e :1'", [ATOM]))
    named = read(tmp_path, cif_text(ORTHO, "_symmetry_space_group_name_H-M 'C c c b :1'", [ATOM]))
    assert len(named) == 16 and sorted_frac(named) == sorted_frac(same)
    assert "two origin choices" in refusal(tmp_path, cif_text(ORTHO, "_symmetry_space_group_name_H-M 'C c c b'", [ATOM]))


@pytest.mark.parametrize("hall", ["-P 2ybc (x-z,y,z)", "-P_2yn", "-P 2yn"])
def test_hall_symbol_with_a_change_of_basis_or_underscores_is_read(tmp_path, hall):
    listed = read(tmp_path, cif_text(MONO, "_symmetry_Int_Tables_number 14", [ATOM], ops=op_strings(14, 2)))
    for header in (f"_space_group_name_Hall '{hall}'", f"_space_group_IT_number 14\n_space_group_name_Hall '{hall}'"):
        assert sorted_frac(read(tmp_path, cif_text(MONO, header, [ATOM]))) == sorted_frac(listed)
    text = refusal(tmp_path, cif_text(MONO, f"_space_group_name_Hall '{hall}'\n_symmetry_space_group_name_H-M 'P 21/c'",
                                      [ATOM]))
    assert "two different settings" in text


def test_every_symbol_item_is_read(tmp_path):
    alt, full = "_space_group_name_H-M_alt", "_space_group_name_H-M_full"
    header = f"_space_group_IT_number 14\n{alt} 'P 21/c'\n{full} 'P 1 21/n 1'"
    assert "two different settings" in refusal(tmp_path, cif_text(MONO, header, [ATOM]))
    assert "two different settings" in refusal(tmp_path, cif_text(MONO, f"{alt} 'P 21/c'\n{full} 'P 1 21/n 1'", [ATOM]))
    assert "no name of space group 14" in refusal(tmp_path, cif_text(MONO, f"_space_group_IT_number 14\n{alt} 'P 21/c'\n"
                                                                    f"{full} 'P n m a'", [ATOM]))
    listed = read(tmp_path, cif_text(MONO, "_symmetry_Int_Tables_number 14", [ATOM], ops=op_strings(14, 2)))
    agree = f"_space_group_IT_number 14\n{alt} 'P 21/n'\n{full} 'P 1 21/n 1'"
    assert sorted_frac(read(tmp_path, cif_text(MONO, agree, [ATOM]))) == sorted_frac(listed)


def test_number_items_that_differ_are_refused(tmp_path):
    header = "_space_group_IT_number 47\n_symmetry_Int_Tables_number 62"
    assert "two different space group numbers (47, 62)" in refusal(tmp_path, cif_text(ORTHO, header, [ATOM]))
    assert len(read(tmp_path, cif_text(ORTHO, "_space_group_IT_number 62\n_symmetry_Int_Tables_number 62", [ATOM]))) == 8
    assert "no number from 1 to 230" in refusal(tmp_path, cif_text(ORTHO, "_space_group_IT_number banana", [ATOM]))


PLACEHOLDER_ITEMS = ["_symmetry_space_group_setting ?", "_symmetry_space_group_setting .",
                     "_space_group.IT_coordinate_system_code ?", "_space_group_name_Hall ?", "_space_group_IT_number ?",
                     "_symmetry_space_group_name_H-M ?"]
PLACEHOLDER_HEADERS = [
    ("_space_group_IT_number 14\n_symmetry_space_group_name_H-M_alt 'P 21/c'", MONO, ATOM),
    ("_symmetry_space_group_name_H-M 'P 21/c'", MONO, ATOM),
    ("_symmetry_space_group_name_H-M 'F m -3 m'", CUBIC, "Na1 Na 0 0 0"),
    ("_space_group_IT_number 225", CUBIC, "Na1 Na 0 0 0")]


@pytest.mark.parametrize("item,header,cell,atom", [(i, h, c, a) for h, c, a in PLACEHOLDER_HEADERS
                                                   for i in PLACEHOLDER_ITEMS if i.split()[0] not in h])
def test_placeholder_item_is_no_statement(tmp_path, item, header, cell, atom):
    got = read(tmp_path, cif_text(cell, f"{header}\n{item}", [atom]))
    assert sorted_frac(got) == sorted_frac(read(tmp_path, cif_text(cell, header, [atom])))


@pytest.mark.parametrize("item", ["_symmetry_space_group_setting \"'?'\"", "_symmetry_space_group_setting '\".\"'",
                                  "_symmetry_Int_Tables_number \"'.'\""])
def test_a_placeholder_with_quotes_inside_is_no_statement(tmp_path, item):
    header = "_symmetry_space_group_name_H-M 'F m -3 m'"
    got = read(tmp_path, cif_text(CUBIC, f"{header}\n{item}", ["Na1 Na 0 0 0"]))
    assert sorted_frac(got) == sorted_frac(read(tmp_path, cif_text(CUBIC, header, ["Na1 Na 0 0 0"])))


def test_placeholder_in_one_symbol_item_does_not_hide_the_next(tmp_path):
    listed = read(tmp_path, cif_text(MONO, "_symmetry_Int_Tables_number 14", [ATOM], ops=op_strings(14, 2)))
    for header in ("_space_group_IT_number 14\n_space_group_name_H-M_alt ?\n_symmetry_space_group_name_H-M 'P 1 21/n 1'",
                   "_space_group_name_H-M_alt .\n_space_group_name_H-M_full 'P 1 21/n 1'"):
        assert sorted_frac(read(tmp_path, cif_text(MONO, header, [ATOM]))) == sorted_frac(listed)


@pytest.mark.parametrize("item", ["_symmetry.space_group_name_H-M 'F m -3 m'", "_symmetry.Int_Tables_number 225",
                                  "_symmetry.space_group_name_Hall '-F 4 2 3'", "_space_group.name_H-M_ref 'F m -3 m'",
                                  "_space_group_name_H-M_ref 'F m -3 m'", "_space_group_name_H-M 'F m -3 m'"])
def test_item_names_of_the_mmcif_dictionary_are_read(tmp_path, item):
    assert len(read(tmp_path, cif_text(CUBIC, item, ["Na1 Na 0 0 0"]))) == 4


@pytest.mark.parametrize("item,name", [("_space_group.IT_coordinate_system_code b1", "coordinate_system_code"),
                                       ("_symmetry_space_group_setting 1", "space_group_setting"),
                                       ("_symmetry_foo_bar 1", "foo_bar"),
                                       ("_space_group.Patterson_name_H-M 'P m m m'", "patterson")])
def test_file_with_a_symmetry_item_that_says_no_group_is_refused(tmp_path, item, name):
    text = refusal(tmp_path, cif_text(MONO, item, [ATOM]))
    assert name in text.lower() and "symmetry operations" in text


def test_file_without_any_symmetry_item_is_still_read_as_p1(tmp_path):
    assert len(read(tmp_path, cif_text(MONO, "_symmetry_cell_setting monoclinic", [ATOM]))) == 1


def _seconds(func, *args):
    import time
    start = time.perf_counter()
    try:
        out = func(*args)
    except ValueError:
        out = "refused"
    return out, time.perf_counter() - start


@pytest.mark.parametrize("tail", ["(H2 O)", ",", "+", "2+", "x", "("])
def test_formula_sum_with_a_tail_that_does_not_match_is_not_slow(tail):
    for head in ("C10 " * 16, "C10" * 16, "C" + " " * 2000 + "H" + " " * 2000, "Cl1.5 H22 " * 8):
        out, seconds = _seconds(cs._formula_counts, head + tail)
        assert out is None
        assert seconds < 2


def test_formula_sum_is_read_as_before():
    assert cs._formula_counts("C12 H22 O11") == {"C": 12.0, "H": 22.0, "O": 11.0}
    assert cs._formula_counts(" Ca0.5 Cl1.5 ") == {"Ca": 0.5, "Cl": 1.5}
    assert cs._formula_counts("C12H22O11") == {"C": 12.0, "H": 22.0, "O": 11.0}
    assert cs._formula_counts("D2 O H2") == {"H": 4.0, "O": 1.0}
    assert cs._formula_counts("C12 H22 O11 (H2 O)") is None
    assert cs._formula_counts("C 1 2") is None
    assert cs._formula_counts("") is None and cs._formula_counts(None) is None


def test_no_other_pattern_is_slow_on_long_hostile_text():
    hostile = ["(" * 3000, "(" + "x" * 5000, "(" + "xy " * 3000, ": " * 3000, "a:" * 3000 + " b", "R " + "R " * 3000 + "x",
               "-P " + "2yn " * 3000, "-P 2yn (" + "x," * 3000, "-P 2yn (" + " 1" * 3000, "P " + "1" * 5000 + "/" * 5000,
               ":" * 20000 + " x", ": " * 20000 + "x:"]
    for text in hostile:
        for func in (cs._split_symbol, cs._mono_axis, cs.hall_operations):
            assert _seconds(func, text)[1] < 2, (func.__name__, text[:20])


def _operation_loop(tag, no, setting):
    return f"loop_\n{tag}\n" + "".join(f"'{op}'\n" for op in op_strings(no, setting))


@pytest.mark.parametrize("placeholder", [
    "_space_group_symop_operation_xyz ?", "_space_group_symop_operation_xyz .", "_space_group_symop.operation_xyz ?",
    "loop_\n_space_group_symop_operation_xyz\n?"])
@pytest.mark.parametrize("real", ["_symmetry_equiv_pos_as_xyz", "_space_group_symop.operation_xyz"])
@pytest.mark.parametrize("first", [True, False])
def test_an_operation_item_that_is_only_a_placeholder_does_not_hide_a_real_list(tmp_path, placeholder, real, first):
    if real in placeholder:
        pytest.skip("the same item")
    # the list is that of P 21/n, the number says 14, which the reader would take as P 21/c
    listed = _operation_loop(real, 14, 2)
    alone = read(tmp_path, cif_text(MONO, f"_space_group_IT_number 14\n{listed}", [ATOM]))
    header = f"{placeholder}\n{listed}" if first else f"{listed}{placeholder}"
    both = read(tmp_path, cif_text(MONO, f"_space_group_IT_number 14\n{header}", [ATOM]))
    assert len(both) == 4 and sorted_frac(both) == sorted_frac(alone)
    assert sorted_frac(both) != sorted_frac(read(tmp_path, cif_text(MONO, "_space_group_IT_number 14", [ATOM])))


def test_a_real_operation_list_next_to_a_placeholder_is_not_checked_against_z(tmp_path):
    header = "_space_group_IT_number 14\n_cell_formula_units_Z 8\n_chemical_formula_sum O\n_space_group_symop_operation_xyz ?\n" \
             + _operation_loop("_symmetry_equiv_pos_as_xyz", 14, 1)
    assert len(read(tmp_path, cif_text(MONO, header, [ATOM]))) == 4


@pytest.mark.parametrize("hall", ["P 5", "P 5z", "-P 5", "P 2yn (x+1/0,y,z)", "-P 2ybc (x-z,y,z+3/0)", "P 41z2",
                                  "P 21y1", "P 2y (x+,y,z)", "P 2y (x++z,y,z)", "P 2y (x,y,)"])
def test_a_hall_symbol_with_an_impossible_part_is_refused_by_name(tmp_path, hall):
    with pytest.raises(ValueError) as info:
        cs.hall_operations(hall)
    assert not isinstance(info.value, (KeyError, ZeroDivisionError))
    assert f"'{hall}'" in str(info.value)
    alone = refusal(tmp_path, cif_text(MONO, f"_space_group_name_Hall '{hall}'", [ATOM]))
    assert f"'{hall}'" in alone and "Hall symbol" in alone
    beside = refusal(tmp_path, cif_text(MONO, f"_space_group_IT_number 14\n_space_group_name_Hall '{hall}'", [ATOM]))
    assert f"'{hall}'" in beside and "Hall symbol" in beside and "cannot be read" in beside


@pytest.mark.parametrize("hall", [
    "-P 2yn (0 0 1) junk", "-P 2yn (0 0 1) (0 0 1)", "-P 2yn (0 0 1) -P 2yn", "-P 2yn (0 0 1) (x,y,z)",
    "-P 2ybc (x-z,y,z) junk", "-P 2ybc (x-z,y,z) (0 0 1)", "-P 2ybc (x-z,y,z) (x-z,y,z)", "-P 2ybc (x-z,y,z)1"])
def test_text_after_a_shift_or_a_change_of_basis_in_a_hall_symbol_is_refused(tmp_path, hall):
    with pytest.raises(ValueError):
        cs.hall_operations(hall)
    assert f"'{hall}'" in refusal(tmp_path, cif_text(MONO, f"_space_group_name_Hall '{hall}'", [ATOM]))
    beside = refusal(tmp_path, cif_text(MONO, f"_space_group_IT_number 14\n_space_group_name_Hall '{hall}'", [ATOM]))
    assert f"'{hall}'" in beside and "cannot be read" in beside


@pytest.mark.parametrize("hall", ["-P 2yn (0 0 1)", "-P 2yn (0 0 1)  ", "-P 2ybc (x-z,y,z)", "-P 2ybc (x-z,y,z) "])
def test_a_shift_or_a_change_of_basis_at_the_end_of_a_hall_symbol_is_read(hall):
    assert len(cs.hall_operations(hall)) == 4


@pytest.mark.parametrize("turns", [1, 10 ** 18, 10 ** 30, -10 ** 18])   # 1.2e19 does not fit in int64
def test_a_shift_beyond_one_cell_in_a_hall_symbol_counts_modulo_the_cell(turns):
    small, large = cs.hall_operations("-P 2yn (0 0 1)"), cs.hall_operations(f"-P 2yn (0 0 {12 * turns + 1})")
    assert sorted(map(str, small)) == sorted(map(str, large))


def test_a_symbol_of_many_colons_is_refused_without_a_long_wait(tmp_path):
    import time
    start = time.perf_counter()
    for number in ("", "\n_space_group_IT_number 14"):
        refusal(tmp_path, cif_text(MONO, f"_symmetry_space_group_name_H-M '{':' * 40000} x'{number}", [ATOM]))
    assert time.perf_counter() - start < 3


@pytest.mark.parametrize("hall", ["P 4*", "P 6*", "P 2*", "-P 6*", "P 4'", "P 6'", 'P 4"', 'P 3"', "P 2 3'"])
def test_a_rotation_that_has_no_such_axis_mark_is_no_hall_symbol(tmp_path, hall):
    with pytest.raises(ValueError):
        cs.hall_operations(hall)
    text = refusal(tmp_path, cif_text(MONO, f"_space_group_name_Hall '{hall}'", [ATOM]))
    assert f"'{hall}'" in text


@pytest.mark.parametrize("hall,count", [("P 3*", 3), ("P 2 2'", 4), ('P 2 2"', 4)])
def test_the_axis_marks_that_fit_their_rotation_are_still_read(hall, count):
    assert len(cs.hall_operations(hall)) == count


@pytest.mark.parametrize("compact,spaced,no", [("R-3mH", "R -3 m :H", 166), ("R3cH", "R 3 c :H", 161),
                                                ("R-3 mH", "R -3 m :H", 166), ("R -3 m H", "R -3 m :H", 166),
                                                ("R-3m H", "R -3 m :H", 166)])
def test_a_trailing_h_without_a_space_after_an_r_group_is_read(tmp_path, compact, spaced, no):
    atoms = ["Al1 Al 0 0 0.3523", "O1 O 0.3064 0 0.25"]
    for number in ("", f"\n_space_group_IT_number {no}"):
        got = read(tmp_path, cif_text(HEX, f"_symmetry_space_group_name_H-M '{compact}'{number}", atoms))
        want = read(tmp_path, cif_text(HEX, f"_symmetry_space_group_name_H-M '{spaced}'{number}", atoms))
        assert len(got) > 0 and sorted_frac(got) == sorted_frac(want)


def test_a_trailing_r_without_a_space_after_an_r_group_means_rhombohedral_axes(tmp_path):
    atoms = ["Al1 Al 0.352 0.352 0.352", "O1 O 0.556 0.944 0.25"]
    got = read(tmp_path, cif_text(RHOMB, "_symmetry_space_group_name_H-M 'R-3cR'", atoms))
    want = read(tmp_path, cif_text(RHOMB, "_symmetry_space_group_name_H-M 'R -3 c :R'", atoms))
    assert len(got) == 10 and sorted_frac(got) == sorted_frac(want)


def test_a_trailing_h_after_a_name_that_is_no_r_group_is_not_cut_off():
    assert cs._split_symbol("R-3mH") == ("R-3m", "h")
    assert cs._split_symbol("RbH") == ("RbH", None)
    assert cs._split_symbol("P 63/m m c H") == ("P 63/m m c H", None)


def test_a_huge_shift_in_a_change_of_basis_is_no_overflow():
    # a shift of whole cells moves nothing
    assert cs.hall_operations("P 2 (x+99999999999999999999,y,z)") == cs.hall_operations("P 2 (x,y,z)")
    assert cs.hall_operations("P 2 (x,y-99999999999999999999,z+99999999999999999999)") == cs.hall_operations("P 2 (x,y,z)")


@pytest.mark.parametrize("tag", ["_symmetry_space_group_name_H-M", "_space_group_name_H-M_alt", "_space_group.name_H-M_alt"])
@pytest.mark.parametrize("empty", ["''", '""'])
def test_an_empty_symbol_item_is_not_given(tmp_path, tag, empty):
    plain = read(tmp_path, cif_text(MONO, "_space_group_IT_number 2", [ATOM]))
    got = read(tmp_path, cif_text(MONO, f"_space_group_IT_number 2\n{tag} {empty}", [ATOM]))
    assert sorted_frac(got) == sorted_frac(plain)
    alone = read(tmp_path, cif_text(MONO, f"{tag} {empty}", [ATOM]))
    assert sorted_frac(alone) == sorted_frac(read(tmp_path, cif_text(MONO, "", [ATOM])))


@pytest.mark.parametrize("no,symbol", [(14, "P 1 21/a 1"), (14, "P121/a1"), (15, "I 1 2/a 1"), (15, "I12/a1"),
                                       (5, "I 1 2 1"), (5, "I121"), (5, "I 1 21 1"), (5, "I1211")])
def test_the_i_and_a_cell_choices_of_unique_axis_b_get_the_reason_with_and_without_spaces(tmp_path, no, symbol):
    text = refusal(tmp_path, cif_text(MONO, f"_space_group_IT_number {no}\n_symmetry_space_group_name_H-M '{symbol}'", [ATOM]))
    assert "another cell choice" in text and "no name" not in text, (symbol, text)


def _compact_monoclinic_names():
    """(no, setting, axis, spaced, compact) for the symbols of ASE written with the unique axis b, a and c."""
    out = []
    for no, setting, symbol in cs._table():
        if no not in cs.MONO_GROUPS:
            continue
        lattice, *tokens = symbol.split()
        x = "".join(tokens)
        for axis, spaced in (("b", f"{lattice} 1 {x} 1"), ("a", f"{lattice} {x} 1 1"), ("c", f"{lattice} 1 1 {x}")):
            out.append((no, setting, axis, spaced, spaced.replace(" ", "")))
    return out


@pytest.mark.parametrize("no,setting,axis,spaced,compact", _compact_monoclinic_names())
@pytest.mark.parametrize("with_number", [True, False])
def test_a_monoclinic_symbol_without_spaces_names_the_same_axis_as_with_spaces(tmp_path, no, setting, axis, spaced,
                                                                               compact, with_number):
    number = f"_space_group_IT_number {no}\n" if with_number else ""
    if axis == "b":
        spaced_atoms = read(tmp_path, cif_text(MONO, f"{number}_symmetry_space_group_name_H-M '{spaced}'", [ATOM]))
        compact_atoms = read(tmp_path, cif_text(MONO, f"{number}_symmetry_space_group_name_H-M '{compact}'", [ATOM]))
        assert sorted_frac(compact_atoms) == sorted_frac(spaced_atoms)
    else:
        text = refusal(tmp_path, cif_text(MONO, f"{number}_symmetry_space_group_name_H-M '{compact}'", [ATOM]))
        assert f"unique axis {axis}" in text, (compact, text)


@pytest.mark.parametrize("compact,spaced,no", [("P1211", "P 1 21 1", 4), ("P121/c1", "P 1 21/c 1", 14),
                                                ("P121/n1", "P 1 21/n 1", 14), ("C12/c1", "C 1 2/c 1", 15),
                                                ("P1m1", "P 1 m 1", 6)])
def test_the_usual_short_spellings_of_unique_axis_b_are_read(tmp_path, compact, spaced, no):
    for number in ("", f"\n_space_group_IT_number {no}"):
        got = read(tmp_path, cif_text(MONO, f"_symmetry_space_group_name_H-M '{compact}'{number}", [ATOM]))
        want = read(tmp_path, cif_text(MONO, f"_symmetry_space_group_name_H-M '{spaced}'{number}", [ATOM]))
        assert sorted_frac(got) == sorted_frac(want)


def test_p2111_is_the_unique_axis_a_and_is_refused_for_that_reason(tmp_path):
    for header in ("_symmetry_space_group_name_H-M 'P2111'", "_symmetry_space_group_name_H-M 'P2111'\n_space_group_IT_number 4"):
        assert "unique axis a" in refusal(tmp_path, cif_text(MONO, header, [ATOM]))


def test_file_without_a_structure_block_is_refused_with_a_sentence(tmp_path):
    assert issubclass(cs.CifRefused, ValueError)
    for text in ("", "\n", "data_empty\n_cell_length_a 4.0\n_cell_length_b 4.0\n_cell_length_c 4.0\n"
                 "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"):
        for kw in ({}, {"index": 0}, {"index": slice(None)}):
            message = refusal_kw(tmp_path, text, **kw)
            assert "no data block with a structure" in message


def test_an_atom_site_without_a_loop_is_refused_with_a_sentence(tmp_path):
    good = cif_text(CUBIC, "_symmetry_space_group_name_H-M 'P 1'", ["Au1 Au 0 0 0"])
    items = zip(("label", "type_symbol", "fract_x", "fract_y", "fract_z"), ("Au1", "Au", "0.0", "0.0", "0.0"))
    single = good.split("loop_")[0] + "".join(f"_atom_site_{name} {value}\n" for name, value in items)
    assert "write the atom sites as a loop_" in refusal(tmp_path, single)


def refusal_kw(tmp_path, text, **kw):
    with pytest.raises(cs.CifRefused) as info:
        read(tmp_path, text, **kw)
    return str(info.value)


def test_atom_sites_without_rows_or_without_a_cell_are_refused_with_a_sentence(tmp_path):
    good = cif_text(CUBIC, "_symmetry_space_group_name_H-M 'P 1'", ["Au1 Au 0 0 0"])
    no_rows = cif_text(CUBIC, "_symmetry_space_group_name_H-M 'P 1'", [])
    assert "no data block with a structure" in refusal(tmp_path, no_rows)
    no_cell = "\n".join(line for line in good.splitlines() if not line.startswith("_cell_length_a"))
    assert "no _cell_length_a" in refusal(tmp_path, no_cell)
    for value in ("?", "0", "-5.431", "nan", "inf"):
        assert f"_cell_length_a is '{value}'" in refusal(tmp_path, good.replace("_cell_length_a 5.431", f"_cell_length_a {value}"))
    for value in ("0", "180", "-90"):
        text = good.replace("_cell_angle_gamma 90", f"_cell_angle_gamma {value}")
        assert text != good and f"_cell_angle_gamma is '{value}'" in refusal(tmp_path, text)
    for atoms in (["Au1 Au ? ? ?"], ["Au1 Au 0 0 0", "H1 H 0.5 . 0.5"]):
        assert "no number as a coordinate" in refusal(
            tmp_path, cif_text(CUBIC, "_symmetry_space_group_name_H-M 'P 1'", atoms))
    assert len(read(tmp_path, good)) == 1
