// Flower Vault 01 — Nature and Elements Edition
// Parametric OpenSCAD model: stepped hexagonal base + rotatable circular insert
// plate with three interchangeable layouts. STARTING DIMENSIONS ONLY: measure
// real vials and caps, then adjust vial_d / vial_clearance before printing.
//
// part:   "base" | "plate" | "bezel" | "medallion" | "assembly"
// layout: "elemental" (N/E/S/W + centre) | "seasonal" (8 + centre) | "seed" (6 + centre)
// center_mode: "vial" (a vial in the centre) | "medallion" (removable plug)
// medallion_style: "blank" | "sunflower" | "flower_of_life" | "tree_rings"
//
// The base is drilled for ALL three layouts, so one base serves every plate.
// Directions carry no fixed meaning; markers are intentionally unlabelled.
// Design interpretation, not a claim about any tradition: the sunflower relief
// uses the golden angle (137.508 deg), a real phyllotaxis pattern.

part            = "assembly";
layout          = "elemental";
center_mode     = "vial";
medallion_style = "sunflower";

// ---- Base ----
hex_flats     = 120;    // across flats of the main body (mm)
base_h        = 14;
foot_step     = 4;      // each foot tier is this much wider across flats
foot_tier_h   = 3;      // two stepped tiers (tree-ring / grounded footprint)
// ---- Plate ----
plate_d       = 112;
plate_h       = 3.5;
recess_clear  = 0.4;
recess_depth  = plate_h + 0.6;
// ---- Vials ----
vial_d        = 18;
vial_clearance= 0.6;
well_depth    = 8;      // leaves ~1.9 mm of floor under the deepest well
// ---- Layout radii ----
r_elemental   = 38;
r_seasonal    = 40;
r_seed        = 28;
// ---- Medallion ----
medallion_d   = 24;     // plug diameter (fits through plate)
flange_d      = 28;     // visible top flange
flange_h      = 1.2;
relief_h      = 0.6;
// ---- Orientation / decoration ----
notch_w       = 3;
notch_d       = 1.5;
bezel_w       = 3.2;    // must fit between plate recess and hex flat (3.6 mm)
bezel_h       = 1.5;
groove_w      = 0.8;    // water-ripple grooves on plate top
groove_d      = 0.6;
$fn = 96;

hex_corners   = hex_flats / cos(30);
recess_r      = plate_d/2 + recess_clear;
well_d        = vial_d + vial_clearance;

// Positions (no centre). Elemental order: N, E, S, W (clockwise / deosil).
function ring_pos(l) =
    l == "elemental" ? [for (a=[90,0,270,180]) [r_elemental*cos(a), r_elemental*sin(a)]]
  : l == "seasonal"  ? [for (i=[0:7]) [r_seasonal*cos(90-45*i), r_seasonal*sin(90-45*i)]]
  :                    [for (i=[0:5]) [r_seed*cos(90-60*i), r_seed*sin(90-60*i)]];

module hex_prism(flats, h) {
    rotate(30) cylinder(d = flats / cos(30), h = h, $fn = 6);
}

module base() {
    difference() {
        union() {
            hex_prism(hex_flats + 2*foot_step, foot_tier_h);                       // widest tier
            translate([0,0,foot_tier_h])   hex_prism(hex_flats + foot_step, foot_tier_h);
            translate([0,0,2*foot_tier_h]) hex_prism(hex_flats, base_h - 2*foot_tier_h);
        }
        translate([0,0,base_h - recess_depth]) cylinder(r = recess_r, h = recess_depth + 0.1);
        // wells for every layout so one base fits all plates
        for (l = ["elemental","seasonal","seed"], p = ring_pos(l))
            translate([p[0], p[1], base_h - recess_depth - well_depth])
                cylinder(d = well_d, h = well_depth + 0.1);
        if (center_mode == "vial")
            translate([0,0,base_h - recess_depth - well_depth])
                cylinder(d = well_d, h = well_depth + 0.1);
    }
}

module plate() {
    difference() {
        cylinder(d = plate_d, h = plate_h);
        for (p = ring_pos(layout))
            translate([p[0], p[1], -0.1]) cylinder(d = well_d, h = plate_h + 0.2);
        translate([0,0,-0.1])
            cylinder(d = center_mode == "vial" ? well_d : medallion_d + 0.4, h = plate_h + 0.2);
        // north alignment notch
        translate([-notch_w/2, plate_d/2 - notch_d, -0.1]) cube([notch_w, notch_d + 0.1, plate_h + 0.2]);
        // water-ripple grooves, outside every layout's wells (max reach ~49.3)
        for (r = [51.6, 53.2])
            translate([0,0,plate_h - groove_d])
                difference() { cylinder(r = r + groove_w/2, h = groove_d + 0.1);
                               translate([0,0,-0.1]) cylinder(r = r - groove_w/2, h = groove_d + 0.3); }
    }
}

module bezel() {
    // Sits on the base top around the plate; ticks every 45 deg, longer at the cardinals.
    translate([0,0,base_h]) difference() {
        cylinder(r = recess_r + bezel_w, h = bezel_h);
        translate([0,0,-0.1]) cylinder(r = recess_r, h = bezel_h + 0.2);
        for (a = [0:45:315]) rotate(a)
            translate([recess_r + 0.6, a % 90 == 0 ? -0.5 : -0.3, bezel_h - 0.6])
                cube([a % 90 == 0 ? bezel_w - 1.2 : bezel_w - 2, a % 90 == 0 ? 1 : 0.6, 0.7]);
    }
}

module medallion_relief() {
    if (medallion_style == "sunflower")         // Vogel spiral, golden angle
        for (i = [1:40]) rotate(i * 137.508) translate([1.5 * sqrt(i), 0, 0]) cylinder(d = 1, h = relief_h, $fn = 16);
    else if (medallion_style == "flower_of_life")   // 2D union of ring outlines, then extruded
        linear_extrude(height = relief_h)
            for (c = concat([[0,0]], [for (i=[0:5]) [3.5*cos(60*i), 3.5*sin(60*i)]]))
                translate(c) difference() { circle(r = 3.4, $fn = 64); circle(r = 3.0, $fn = 64); }
    else if (medallion_style == "tree_rings")
        for (r = [3, 6, 9, 12]) difference() { cylinder(r = r, h = relief_h); translate([0,0,-0.1]) cylinder(r = r - 0.8, h = relief_h + 0.2); }
}

module medallion() {
    cylinder(d = medallion_d, h = plate_h);                                  // plug
    translate([0,0,plate_h]) cylinder(d = flange_d, h = flange_h);           // flange
    translate([0,0,plate_h + flange_h]) medallion_relief();
}

module assembly() {
    base();
    translate([0,0,base_h - recess_depth]) color("tan") plate();
    color("sienna") bezel();
    if (center_mode == "medallion")
        translate([0,0,base_h - recess_depth]) color("goldenrod") medallion();
}

if (part == "base") base();
else if (part == "plate") plate();
else if (part == "bezel") bezel();
else if (part == "medallion") medallion();
else assembly();

// ---- Fit checks (echoed on render) ----
echo(str("bezel outer radius = ", recess_r + bezel_w, " (hex half-flat = ", hex_flats/2, ")"));
echo(str("seasonal neighbour gap = ", 2*r_seasonal*sin(22.5) - vial_d, " mm"));
echo(str("seed neighbour gap = ", r_seed - vial_d, " mm"));
echo(str("elemental edge margin = ", plate_d/2 - (r_elemental + vial_d/2), " mm"));
echo(str("floor under deepest well = ", base_h - recess_depth - well_depth, " mm"));
echo(str("medallion flange clear of nearest well (seed) = ", r_seed - well_d/2 - flange_d/2, " mm"));
