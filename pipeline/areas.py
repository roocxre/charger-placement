"""Study areas. German ones are the paper's (Sec. 5.3). US ones are chosen by rule (pipeline/select_areas.py -> us_areas.json): for each city one
area typical of each third of the population by housing type. HAND_PICKED is the earlier choice, kept only for comparison."""
import json, os
PAPER = {"hannover_1": (1947, 4766, 55), "hannover_2": (1707, 4121, 50), "dresden_1": (1919, 4849, 29), "dresden_2": (1897, 4572, 27)}
H = ", Hannover, Germany"
D = ", Dresden, Germany"
AREAS = {
    "hannover_1": dict(country="DE", places=["Stadtbezirk Mitte" + H, "Vahrenwald-List" + H, "Bothfeld-Vahrenheide" + H]),
    "hannover_2": dict(country="DE", places=["Linden-Limmer" + H, "Stadtbezirk Ricklingen" + H, "Ahlem-Badenstedt-Davenstedt" + H]),
    "dresden_1": dict(country="DE", places=["Weixdorf" + D, ("Klotzsche" + D, 2), ("Pieschen" + D, 2), "Neustadt" + D]),
    "dresden_2": dict(country="DE", places=["Altstadt" + D, ("Prohlis" + D, 2), ("Blasewitz" + D, 1)]),   # the quarter, not the borough: gives the paper's 1897 nodes exactly
}
_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "us_areas.json")
if os.path.exists(_f):
    with open(_f) as _h:
        AREAS.update(json.load(_h))
HAND_PICKED = {
    "chicago_1": dict(country="US", city="chicago", districts=[8, 32, 28, 33]),        # Near North, Loop, Near West, Near South
    "chicago_2": dict(country="US", city="chicago", districts=[3, 4, 5, 6, 7, 77]),     # Uptown, Lincoln Square, North Center, Lake View, Lincoln Park, Edgewater
    "newyork_1": dict(country="US", city="newyork", districts=[101, 102, 103, 104, 105, 106]),   # Manhattan south of about 59th St
    "newyork_2": dict(country="US", city="newyork", districts=[402, 404]),             # Queens: Sunnyside-Woodside, Elmhurst-Corona
}
