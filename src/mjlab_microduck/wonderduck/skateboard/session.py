"""What the skateboard policy is asked, second by second.

The duck stands on the board, where a person has put it. A speed other than 0 means push
off and ride, 0 means brake and hold still. Training, the tests and the robot all build
the policy's 13 command inputs with :func:`command`.
"""

import math

BEAT = 2.         # Seconds from one push to the next.
PUSHING = .6      # Share of a beat in which the rear foot may be off the deck.
TOP_SPEED, LEAST_SPEED = .4, .15
MAX_CURVATURE = 1.  # Of the path, 1/m: turning slower when rolling slower.
MAX_ALONG, MAX_ACROSS = .13, .065  # A trunk further from the middle of the board is not riding it.
FLIPPED = 30.     # Degrees. A board that leans further has tipped over; steering takes 12.


def command(speed, turn, since_go):
    """The policy's command inputs: velocity (3), head slots (4) and body slots (6).

    ``speed`` is along the board, positive to the duck's left. ``since_go`` counts the seconds
    since it was last 0 and gives the beat of the pushes. Every number sits in a slot that
    changes sign, or doesn't, as it should when left and right are swapped.
    """
    if speed == 0.:
        return [0.] * 13
    beat = 2 * math.pi * since_go / BEAT
    return [0., speed, turn, math.sin(beat), math.cos(beat), *[0.] * 8]
