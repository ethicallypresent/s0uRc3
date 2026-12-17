// Flower Vault 01 — Nature and Elements Edition
// Parametric OpenSCAD model: hexagonal base + rotatable circular insert plate
// with three interchangeable layouts. STARTING DIMENSIONS ONLY: measure real
// vials and caps, then adjust vial_d / vial_clearance before printing.
//
// Usage: set `part` below (or pass -D 'part="plate"' on the command line).
//   part = "base"    -> hexagonal shell with circular locating recess
//   part = "plate"   -> insert plate for the chosen `layout`
//   part = "bezel"   -> removable compass ring (direction markers)
//   part = "medallion" -> blank central medallion insert
//   part = "assembly" -> all parts stacked, for visual check only
//
// layout: "elemental" (N/E/S/W + centre), "seasonal" (8 + centre), "seed" (6 + centre)
//
// Design note: directions are NOT fixed meanings. The plate rotates; the north
// notch on the plate lines up with the bezel's north mark. Labels are the
// practitioner's choice (blank marker set is intended).

part   = "assembly";
layout = "elemental";

// ---- Base ----
hex_flats     = 120;    // across flats (mm)
base_h        = 14;     // base thickness
// ---- Plate ----
plate_d       = 112;    // circular insert diameter
plate_h       = 3.5;    // insert thickness (3-4)
recess_clear  = 0.4;    // radial clearance so plate rotates
recess_depth  = plate_h + 0.6;
// ---- Vials ----
vial_d        = 18;     // max vial body diameter
vial_clearance= 0.6;    // total diametral clearance for well
well_depth    = 9;      // depth drilled into base below the plate (vial seat)
// ---- Layout radii ----
r_elemental   = 38;
r_seasonal    = 40;
r_seed        = 28;
// ---- Center medallion ----
medallion_d   = 24;
medallion_h   = 2;
// ---- Orientation features ----
notch_w       = 3;
notch_d       = 1.5;
bezel_w       = 6;      // radial width of compass bezel ring
$fn = 96;

hex_corners = hex_flats / cos(30);

function layout_positions(l) =
    l == "elemental" ? concat([[0,0]], [for (a=[90,0,270,180]) [r_elemental*cos(a), r_elemental*sin(a)]])
  : l == "seasonal"  ? concat([[0,0]], [for (i=[0:7]) [r_seasonal*cos(90-45*i), r_seasonal*sin(90-45*i)]])
  : concat([[0,0]], [for (i=[0:5]) [r_seed*cos(90-60*i), r_seed*sin(90-60*i)]]);
// elemental order after the centre: N, E, S, W (clockwise / deosil from north)

module hex_shell() {
    rotate(30) cylinder(d = hex_corners, h = base_h, $fn = 6);
}

module base() {
    difference() {
        hex_shell();
        // locating recess for the rotating plate
        translate([0,0,base_h - recess_depth])
            cylinder(d = plate_d + 2*recess_clear, h = recess_depth + 0.1);
        // vial wells below plate, for every layout position of the active layout
        for (p = layout_positions(layout))
            translate([p[0], p[1], base_h - recess_depth - well_depth])
                cylinder(d = vial_d + vial_clearance, h = well_depth + 0.1);
    }
}

module plate() {
    difference() {
        cylinder(d = plate_d, h = plate_h);
        for (p = layout_positions(layout))
            translate([p[0], p[1], -0.1])
                cylinder(d = vial_d + vial_clearance, h = plate_h + 0.2);
        // north alignment notch on rim
        translate([-notch_w/2, plate_d/2 - notch_d, -0.1])
            cube([notch_w, notch_d + 0.1, plate_h + 0.2]);
    }
}

module bezel() {
    // sits on top of the base around the plate; four cardinal ticks + optional 45-degree ticks
    ring_in  = plate_d/2 + recess_clear;
    translate([0,0,base_h]) difference() {
        cylinder(d = 2*(ring_in + bezel_w), h = 1.5);
        translate([0,0,-0.1]) cylinder(d = 2*ring_in, h = 1.7);
        // engraved ticks
        for (a = [0:45:315])
            rotate(a) translate([ring_in + 1, -(a % 90 == 0 ? 0.8 : 0.4), 1.0])
                cube([a % 90 == 0 ? bezel_w - 2 : bezel_w - 3.5, a % 90 == 0 ? 1.6 : 0.8, 0.6]);
    }
}

module medallion() {
    cylinder(d = medallion_d, h = medallion_h);
}

module assembly() {
    base();
    translate([0,0,base_h - recess_depth]) color("tan") plate();
    color("sienna") bezel();
    translate([0,0,base_h - recess_depth + plate_h]) color("goldenrod") medallion();
}

if (part == "base") base();
else if (part == "plate") plate();
else if (part == "bezel") translate([0,0,-base_h]) bezel();
else if (part == "medallion") medallion();
else assembly();

// ---- Fit checks (echoed on render) ----
echo(str("hex across corners = ", hex_corners));
echo(str("seasonal neighbour gap = ", 2*r_seasonal*sin(22.5) - vial_d, " mm"));
echo(str("seed neighbour gap = ", r_seed - vial_d, " mm"));
echo(str("elemental edge margin = ", plate_d/2 - (r_elemental + vial_d/2), " mm"));
