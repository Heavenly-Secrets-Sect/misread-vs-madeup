import pytest

from mvm import hours

WEEK = {"Monday": "11:0-21:0", "Tuesday": "11:0-21:0", "Wednesday": "11:0-21:0", "Thursday": "11:0-21:0", "Friday": "11:0-22:0", "Saturday": "11:0-22:0"}


@pytest.mark.parametrize("text,kinds", [
    ("Open Monday to Thursday from 11 AM to 9 PM and Friday and Saturday from 11:00 AM to 10:00 PM.", []),
    ("It is open from 11:00 to 21:00 on Monday through Thursday, and 11:00 to 22:00 on Friday and Saturday.", []),
    ("Open 11 a.m. to 9 p.m. Monday to Saturday.", ["other_day", "other_day"]),
    ("Open Monday to Saturday from 11:00 AM to 9:00 PM, with extended hours until 10:00 PM on Fridays and Saturdays.", []),
    ("Open every day except Sunday from 11 am to 9 pm.", ["other_day", "other_day"]),
    ("Open on Sunday from 11 am to 9 pm.", ["day_not_in_table"]),
    ("Open on Monday from 11 pm to 9 am.", ["am_pm"]),
    ("Open on Monday from 11 am to 10:30 pm.", ["not_in_table"]),
    ("Happy hour runs from 4 pm to 7 pm daily.", []),
    ("Rated 3 to 4 stars by 10 to 20 people on Monday.", []),
])
def test_check(text, kinds):
    assert [e["kind"] for e in hours.check(text, WEEK)["errors"]] == kinds


def test_bullets_keep_their_own_day():
    text = "Hours:\n- Monday: 11:00 AM - 9:00 PM\n- Friday: 11:00 AM - 9:00 PM\n- Sunday: closed"
    c = hours.check(text, WEEK)
    assert c["n"] == 2 and [e["day"] for e in c["errors"]] == ["friday"]


def test_midnight_and_noon():
    assert hours.check("Open on Monday from noon to midnight.", {"Monday": "12:0-0:0"})["errors"] == []
