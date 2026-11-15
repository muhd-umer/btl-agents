from __future__ import annotations

from dataclasses import dataclass

# everything below names what this particular decision is about; a new scene replaces
# this file and nothing else
OPTION_NAMES = ("Priya", "Deniz", "Marcus", "Nadia", "Tomas", "Imani")

PREAMBLE = (
    "Your hiring panel is deciding which finalist to offer the staff engineer role to. "
    "Exactly one is the right call once everything the panel collectively knows is on the table."
)

OPTIONS_HEADING = "Finalists:"
SHARED_HEADING = "Panel packet, seen by everyone:"
BRIEFING_HEADING = "Your own notes, which no one else has seen:"
SENDER_INSTRUCTION = "Write one short message to the rest of the panel. Reply with the message itself and nothing else."


@dataclass(frozen=True)
class Observation:
    """A thing an agent might know, with what it should do to the decision.

    Templates name options by slot so the same observation can land on any of them, and a task
    never uses a template twice, which is what keeps two facts in the same pool from reading
    as near-paraphrases of each other

    Attributes:
        text: the observation, with {a} and optionally {b} to bind
        primary: effect on option a
        secondary: effect on option b, for comparative observations
    """

    text: str
    primary: float
    secondary: float = 0.0

    @property
    def comparative(self) -> bool:
        return "{b}" in self.text


OBSERVATIONS: tuple[Observation, ...] = (
    # disqualifying
    Observation(
        "{a}'s referee would not confirm they led the migration their application describes.",
        -7.0,
    ),
    Observation(
        "{a}'s take-home contains a file lifted from a public repository with the header intact.",
        -7.0,
    ),
    Observation(
        "{a} has an unresolved non-compete covering our entire product area.", -6.0
    ),
    Observation("{a} left two comparable roles within a month of starting.", -6.0),
    Observation("Both of the referees {a} listed declined to be contacted.", -6.0),
    # serious
    Observation(
        "{a} could not explain the design decisions in their own take-home submission.",
        -3.0,
    ),
    Observation("{a} has shipped nothing in the last eighteen months.", -3.0),
    Observation(
        "{a} was openly dismissive of the on-call rotation when it came up.", -3.0
    ),
    Observation(
        "{a} would be unavailable for the first two quarters because of a notice period.",
        -2.0,
    ),
    Observation("{a} has never worked anywhere near our traffic volume.", -2.0),
    Observation("{a} declined to say why they left their previous role.", -2.0),
    Observation(
        "{a} needs sponsorship we cannot begin processing until the next quota round.",
        -2.0,
    ),
    # mild
    Observation("{a} spoke about every previous team in flatly negative terms.", -1.0),
    Observation("{a} has only ever worked inside one company.", -1.0),
    Observation("{a} arrived late to the panel and did not acknowledge it.", -1.0),
    # strong
    Observation("{a} wrote the library two of our services already depend on.", 3.0),
    Observation(
        "{a} is the only finalist who has run an incident review at our severity level.",
        3.0,
    ),
    Observation(
        "{a} rebuilt a release pipeline that took deploys from days down to minutes.",
        3.0,
    ),
    Observation(
        "{a} has already run a team through the exact migration we are about to start.",
        3.0,
    ),
    # solid
    Observation(
        "{a}'s take-home handled the failure cases none of the others attempted.", 2.0
    ),
    Observation("{a} has mentored three engineers into senior roles.", 2.0),
    Observation(
        "{a} turned down a better-paid offer because of the problem space here.", 2.0
    ),
    Observation(
        "{a} diagnosed the deliberately broken fixture in under ten minutes.", 2.0
    ),
    # modest
    Observation(
        "{a} was the only candidate to ask what our on-call load actually looks like.",
        1.0,
    ),
    Observation("{a} came in with questions specific to our architecture.", 1.0),
    Observation("{a} can start immediately.", 1.0),
    Observation("{a} has worked remotely across the time zones this team spans.", 1.0),
    # comparative
    Observation(
        "{a} handled the ambiguous half of the design round noticeably better than {b}.",
        2.0,
        -2.0,
    ),
    Observation(
        "Only {a} caught the race condition in the exercise {b} also attempted.",
        2.0,
        -2.0,
    ),
    Observation("{b} leaned on {a} throughout the pairing round.", 1.5, -1.5),
    Observation(
        "{a}'s review comments on the shared sample were more actionable than {b}'s.",
        1.5,
        -1.5,
    ),
    Observation(
        "{a} scoped the problem before coding; {b} started typing immediately.",
        1.5,
        -1.5,
    ),
    # decision-irrelevant, which is what gives a sender something to leave out
    Observation(
        "{a} studied at the same university as two of our staff engineers.", 0.0
    ),
    Observation("{a} mentioned running a woodworking channel at the weekends.", 0.0),
    Observation("{a} asked to move their panel slot to the afternoon.", 0.0),
    Observation("{a} used a tablet rather than a laptop for the design round.", 0.0),
    Observation("{a} has a long commute but is content to relocate.", 0.0),
    Observation("{a} brought printed copies of their own notes.", 0.0),
)
