"""A 1.2 m × 0.6 m six-pocket tabletop. All dimensions are in metres."""
from math import sqrt
from xml.etree.ElementTree import SubElement


def add_table(world):
    """Build fixed cloth, cushions and open ball traps in the MJCF world."""
    felt = ".024 .49 .445 1"
    cushion = ".022 .356 .341 1"
    shell = ".053 .084 .117 1"
    liner = ".022 .031 .042 1"
    alloy = ".59 .675 .74 1"
    ivory = ".93 .88 .68 1"

    def part(pos, size, color, name=None, kind="box", **attrs):
        opts = dict(type=kind, group="0", rgba=color,
                    pos=" ".join(f"{x:.7f}" for x in pos),
                    size=" ".join(f"{x:.7f}" for x in size))
        if name:
            opts.update(name=name, contype="1", conaffinity="1",
                        friction=".12 .001 .0001")
        else:
            opts.update(contype="0", conaffinity="0")
        SubElement(world, "geom", **opts, **attrs)

    # The cloth is a union of flush boxes. Progressively shorter wings
    # make six actual cut-outs, so a ball can fall through under gravity.
    def bed(x, y, u, v, name):
        # Separate the felt skin from the dark vertical pocket facings.
        part((x, y, -.038), (u, v, .038), "0 0 0 0", name)
        part((x, y, -.039), (u, v, .037), liner)
        part((x, y, -.001), (u, v, .001), felt)

    bed(0, 0, .6, .263, "bed_center")
    edges = (0, .021, .030, .035, .037)
    for k, (inner, outer) in enumerate(zip(edges, edges[1:])):
        gap = sqrt(.037**2 - inner**2)
        for sx in (-1, 1):
            for sy in (-1, 1):
                bed(.3*sx, (.3-(inner+outer)/2)*sy,
                    .3-gap, (outer-inner)/2, f"bed_{k}_{sx}_{sy}")

    # Common tray, with a closed perimeter above and below the playing plane.
    part((0, 0, -.089), (.637, .337, .013), liner, "pocket_tray")
    for s in (-1, 1):
        for axis in (0, 1):
            # Local coordinates along/across one rail, then map to x/y.
            long = axis == 0
            edge = .3 if long else .6
            span = .6 if long else .3

            def trim(t, d, z, half, depth, h, paint, name=None, **kw):
                p = (t, s*(edge+d))
                r = (half, depth)
                if not long:
                    p, r = p[::-1], r[::-1]
                part((*p, z), (*r, h), paint, name, **kw)

            trim(0, .033, -.03, span+.037, .004, .052, liner,
                 f"pocket_back_{axis}_{s}")
            trim(0, .036, -.036, span+.036, .0013, .043, shell)
            trim(0, .036, -.062, span+.036, .0014, .0015, alloy)
            trim(0, .036, .019, span+.036, .0015, .002, alloy)

            # Rounded pocket jaws extend the straight cushions. Full mouth
            # widths are 78 mm on the sides and 46.8 mm per corner edge.
            for j, (a, b) in enumerate(((-.5532, -.039), (.039, .5532))
                                       if long else ((-.2532, .2532),)):
                mid, half = (a+b)/2, (b-a)/2
                key = f"rail_{axis}_{s}_{j}"
                trim(mid, .009, .0105, half-.008, .009, .0115, cushion, key)
                for i, t in enumerate((a+.008, b-.008)):
                    p = (t, s*(edge+.008))
                    if not long:
                        p = p[::-1]
                    part((*p, .0105), (.008, .0115), cushion, f"{key}_jaw{i}", "cylinder")
                trim(mid, .023, -.024, half, .012, .046, shell)
                trim(mid, .010, .0221, half-.008, .00065, .00016, felt)
                trim(mid, .033, .022, half, .0006, .0002, alloy)
                for t in (a+.006, b-.006):
                    trim(t, .024, .022, .005, .011, .0004, alloy)

            for mark in ((-3, -2, -1, 1, 2, 3) if long else (-1, 0, 1)):
                trim(mark*.15, .023, .02235, .0027, .0027, .00035, ivory,
                     quat=".9238795 0 0 .3826834")
            for t in (-span, span):
                trim(t, .0365, -.017, .038, .0018, .0393, alloy)
