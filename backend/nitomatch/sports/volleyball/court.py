"""The court a camera is calibrated on: its named marks and lines, on the ground and in the air.

Court frame, in metres: x across the court (0 on the left sideline seen from end A, `width` on the right one), y
along it (0 on end line A, `length` on end line B, the net above y = length / 2), z up from the floor.

On the ground: the corners, the ends of the centre line and of the attack lines (indoor only: a beach court has
neither), and the lines themselves. In the air, what stands at a set height above a sideline: the top of the net
(its white tape) and the antennas, which rise 0.8 m above it from the outer edge of the side bands, right above
the sidelines. The net posts are left out: their distance from the court is not set by the rules.

The net height depends on the category (2.43 m for men, 2.24 m for women, lower for the young players): give the
one of the match.
"""

from dataclasses import dataclass

ANTENNA_ABOVE_NET_M = 0.8
ATTACK_LINE_M = 3.0  # from the centre line, indoor


@dataclass(frozen=True)
class Court:
    length: float = 18.0
    width: float = 9.0
    net_height: float = 2.43
    attack_lines: bool = True  # indoor; a beach court has no centre line and no attack line

    @property
    def net_y(self) -> float:
        return self.length / 2

    def marks(self) -> dict[str, tuple[float, float, float]]:
        """Named points whose place is known: name -> (x, y, z)."""
        w, ln, net = self.width, self.length, self.net_y
        top, antenna = self.net_height, self.net_height + ANTENNA_ABOVE_NET_M
        out = {
            "corner_a_left": (0.0, 0.0, 0.0),
            "corner_a_right": (w, 0.0, 0.0),
            "corner_b_left": (0.0, ln, 0.0),
            "corner_b_right": (w, ln, 0.0),
            "net_left": (0.0, net, top),  # where the left antenna crosses the net's tape
            "net_right": (w, net, top),
            "antenna_left_top": (0.0, net, antenna),
            "antenna_right_top": (w, net, antenna),
        }
        if self.attack_lines:
            out |= {
                "centre_left": (0.0, net, 0.0),
                "centre_right": (w, net, 0.0),
                "attack_a_left": (0.0, net - ATTACK_LINE_M, 0.0),
                "attack_a_right": (w, net - ATTACK_LINE_M, 0.0),
                "attack_b_left": (0.0, net + ATTACK_LINE_M, 0.0),
                "attack_b_right": (w, net + ATTACK_LINE_M, 0.0),
            }
        return out

    def lines(self) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]]:
        """Named straight lines: name -> (one end, the other end), each (x, y, z)."""
        w, ln, net = self.width, self.length, self.net_y
        top, antenna = self.net_height, self.net_height + ANTENNA_ABOVE_NET_M
        out = {
            "sideline_left": ((0.0, 0.0, 0.0), (0.0, ln, 0.0)),
            "sideline_right": ((w, 0.0, 0.0), (w, ln, 0.0)),
            "end_line_a": ((0.0, 0.0, 0.0), (w, 0.0, 0.0)),
            "end_line_b": ((0.0, ln, 0.0), (w, ln, 0.0)),
            "net_tape": ((0.0, net, top), (w, net, top)),
            "antenna_left": ((0.0, net, top), (0.0, net, antenna)),
            "antenna_right": ((w, net, top), (w, net, antenna)),
        }
        if self.attack_lines:
            out |= {
                "centre_line": ((0.0, net, 0.0), (w, net, 0.0)),
                "attack_line_a": ((0.0, net - ATTACK_LINE_M, 0.0), (w, net - ATTACK_LINE_M, 0.0)),
                "attack_line_b": ((0.0, net + ATTACK_LINE_M, 0.0), (w, net + ATTACK_LINE_M, 0.0)),
            }
        return out


INDOOR = Court()
BEACH = Court(length=16.0, width=8.0, attack_lines=False)
