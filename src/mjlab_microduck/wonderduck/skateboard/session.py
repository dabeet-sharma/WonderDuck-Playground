"""One skateboard session, from standing beside the board to standing on the floor again.

The robot cannot measure where the board is, so the policy works by the clock: whoever
runs it counts the seconds since "get on" and since "get off". Training, the tests and
the robot all build the policy's 13 command inputs with :func:`command`.
"""

import math

WAIT = .6        # Seconds of standing beside the board.
GET_ON = 3.5
BRAKE = 2.5      # The speed command is 0 and the duck is still on the board.
STEP_OFF = 2.5
AFTER = 1.5      # Standing on the floor again.
WALK_S, WALK_SPEED = 1.1, .15  # The walking command that starts both steps.
BEAT = 2.         # Seconds from one push to the next.
PUSHING = .6      # Share of a beat in which the rear foot may be off the deck.
BESIDE = .085    # From the middle of the board to the trunk at the start, metres.
MAX_ALONG, MAX_ACROSS = .13, .065  # A trunk further from the middle of the board is not riding it.
LOST = .2         # While getting on, this far from it means the board got away.
ONE_FOOT_BY = 2.2  # Seconds after "get on" by which a foot has to be on the deck.
FLIPPED = 30.      # Degrees. A board that leans further has tipped over; steering takes 12.
ROUNDING = 1e-3
TOP_SPEED, LEAST_SPEED = .4, .15
STAGES = ("wait", "get_on", "ride", "brake", "step_off", "after")


def stage(clock, ride_s):
    """Index in STAGES. ``ride_s`` is how long the duck is asked to ride."""
    ends = (WAIT, WAIT + GET_ON, WAIT + GET_ON + ride_s, WAIT + GET_ON + ride_s + BRAKE,
            WAIT + GET_ON + ride_s + BRAKE + STEP_OFF)
    return sum(clock + ROUNDING >= end for end in ends)


def command(clock, ride_s, speed, turn):
    """The policy's command inputs: velocity (3), head slots (4) and body slots (6).

    ``speed`` is along the board, positive to the duck's left. Every number sits in a slot
    that changes sign, or doesn't, as it should when left and right are swapped.
    """
    now = STAGES[stage(clock, ride_s)]
    since_on = clock - WAIT
    since_off = since_on - GET_ON - ride_s
    walking = any(0. <= since + ROUNDING < WALK_S for since in (since_on, since_off - BRAKE))
    riding = now == "ride"
    beat = 2 * math.pi * (since_on - GET_ON) / BEAT
    pushing = riding and speed != 0.
    clamp = lambda value: min(max(value, 0.), 1.)
    return [WALK_SPEED if walking else 0., speed if riding else 0., turn if riding else 0.,
            math.sin(beat) if pushing else 0., math.cos(beat) if pushing else 0., 0., 0.,
            clamp(since_on / GET_ON), 0., clamp(since_off / (BRAKE + STEP_OFF)), 0., 0., 0.]


def length(ride_s):
    return WAIT + GET_ON + ride_s + BRAKE + STEP_OFF + AFTER
