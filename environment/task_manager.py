"""Tasks, success checks, rewards and episode bookkeeping.

A task puts the desktop into its initial state, says what it wants next
(`expectation()` -> (char to type, click target); a click target "right:<widget>" means a
right-click) and decides success from the desktop
state alone -- never from what the robot did -- so scripted and learned policies are judged
the same way.

Task kinds, by difficulty level (number of distinct sub-goals / skills chained):
    L1 type_key       press one key; the character must appear in the text editor (milestone 1)
    L1 open_app       open an app by clicking its dock icon
    L1 close_window   close the open app with the window's close button
    L1 switch_app     with one window already open, switch to another app from the dock
    L2 type_text      type a string into the text editor
    L2 clear_text     clear prefilled editor text with the right-click menu (right-click, then
                      left-click "Clear all")
    L2 open_file      open the Files app, then open a named file in the editor
    L2 append_text    the editor holds a note; type more text onto the end of it
    L2 close_via_menu close the open app with the right-click context menu, not the X button
    L3 search         click the search field, type a query, press Enter, see results
    L3 open_result    search, then open a specific result page
    L3 edit_text      a draft has a mistake; backspace the wrong tail and type the correct one
    L4 write_note     open the editor, clear the old draft with the right-click menu, type a note

Content (the strings / files / apps each task uses) is split into disjoint train / test sets
(SPLITS below), so the test split measures generalisation to unseen content. 13 task
templates x this content give the benchmark's episodes (environment suite in benchmark/).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from environment.browser import Desktop, click_target, split_click
from environment.keyboard_layout import TYPEABLE_CHARS
from environment.ui_events import UIEvent
from environment.web_content import PAGE_BY_ID, search


def _typing_expectation(current: str, target: str) -> str | None:
    """Next key to press to turn `current` into `target` (backspace on a typo)."""
    if not target.startswith(current):
        return "\b"
    return target[len(current)] if len(current) < len(target) else None


def _prefix_fraction(current: str, target: str) -> float:
    n = 0
    for a, b in zip(current, target):
        if a != b:
            break
        n += 1
    return n / max(len(target), 1)


class Task:
    name = "task"
    level = 1  # difficulty level (see module docstring)

    @property
    def instruction(self) -> str:
        raise NotImplementedError

    @property
    def time_limit(self) -> float:
        return 20.0

    def setup(self, desktop: Desktop) -> None:
        raise NotImplementedError

    def expectation(self, desktop: Desktop) -> tuple[str | None, str | None]:
        """(character to type next, widget to click next); both None when nothing is needed."""
        raise NotImplementedError

    def progress(self, desktop: Desktop) -> float:
        return float(self.success(desktop))

    def success(self, desktop: Desktop) -> bool:
        raise NotImplementedError

    def spec(self) -> dict:
        return {"task": self.name}


class TypeTextTask(Task):
    name = "type_text"
    level = 2

    def __init__(self, text: str):
        bad = set(text) - set(TYPEABLE_CHARS)
        if bad:
            raise ValueError(f"cannot type {sorted(bad)} on the simulated keyboard")
        self.text = text

    @property
    def instruction(self):
        return f'Type "{self.text}" in the text editor'

    @property
    def time_limit(self):
        return 6.0 + 1.0 * len(self.text)

    def setup(self, desktop):
        desktop.reset(active="editor")

    def expectation(self, desktop):
        editor = desktop.apps["editor"]
        if desktop.active != "editor":
            return None, "dock:editor"
        if not editor.focused:
            return None, "editor:text"
        return _typing_expectation(editor.text, self.text), None

    def progress(self, desktop):
        return _prefix_fraction(desktop.apps["editor"].text, self.text)

    def success(self, desktop):
        return desktop.apps["editor"].text == self.text

    def spec(self):
        return {"task": self.name, "text": self.text}


class TypeKeyTask(TypeTextTask):
    """Milestone 1: one physical key press -> one character in the editor."""

    name = "type_key"
    level = 1

    def __init__(self, text: str):
        if len(text) != 1:
            raise ValueError("type_key expects exactly one character")
        super().__init__(text)

    @property
    def instruction(self):
        return f'Press the "{self.text}" key'


class SearchTask(Task):
    name = "search"
    level = 3

    def __init__(self, text: str):
        bad = set(text) - set(TYPEABLE_CHARS)
        if bad:
            raise ValueError(f"cannot type {sorted(bad)} on the simulated keyboard")
        self.text = text

    @property
    def instruction(self):
        return f'Search the web for "{self.text}"'

    @property
    def time_limit(self):
        return 15.0 + 1.0 * len(self.text)

    def setup(self, desktop):
        desktop.reset(active="browser")

    def _searched(self, desktop) -> bool:
        browser = desktop.apps["browser"]
        return browser.page == "results" and browser.last_query == self.text

    def expectation(self, desktop):
        browser = desktop.apps["browser"]
        if self._searched(desktop):
            return None, None
        if desktop.active != "browser":
            return None, "dock:browser"
        if browser.page == "doc":
            return None, "browser:back"
        if not browser.field_focused:
            return None, "browser:search_field"
        return _typing_expectation(browser.query, self.text) or "\n", None

    def progress(self, desktop):
        browser = desktop.apps["browser"]
        if self._searched(desktop):
            return 1.0
        return 0.2 * browser.field_focused + 0.7 * _prefix_fraction(browser.query, self.text)

    def success(self, desktop):
        return self._searched(desktop)

    def spec(self):
        return {"task": self.name, "text": self.text}


class OpenResultTask(SearchTask):
    """Search for `text` and open the result page `page_id` (default: the top hit)."""

    name = "open_result"
    level = 3

    def __init__(self, text: str, page_id: str | None = None):
        super().__init__(text)
        hits = search(text)
        if not hits:
            raise ValueError(f"query {text!r} has no results")
        self.page_id = page_id or hits[0].id
        if self.page_id not in [h.id for h in hits]:
            raise ValueError(f"{self.page_id!r} is not in the results for {text!r}")

    @property
    def instruction(self):
        return f'Search for "{self.text}" and open "{PAGE_BY_ID[self.page_id].title}"'

    @property
    def time_limit(self):
        return 25.0 + 1.0 * len(self.text)

    def expectation(self, desktop):
        browser = desktop.apps["browser"]
        if self.success(desktop):
            return None, None
        if self._searched(desktop):
            index = [r.id for r in browser.results].index(self.page_id)
            return None, f"browser:result:{index}"
        return super().expectation(desktop)

    def progress(self, desktop):
        return 1.0 if self.success(desktop) else 0.8 * super().progress(desktop)

    def success(self, desktop):
        browser = desktop.apps["browser"]
        return browser.page == "doc" and browser.doc is not None and browser.doc.id == self.page_id

    def spec(self):
        return {"task": self.name, "text": self.text, "page_id": self.page_id}


class OpenAppTask(Task):
    name = "open_app"
    level = 1

    def __init__(self, text: str):
        if text not in ("browser", "editor", "files"):
            raise ValueError(f"unknown app {text!r}")
        self.text = text

    @property
    def instruction(self):
        return f"Open the {self.text} app"

    @property
    def time_limit(self):
        return 12.0

    def setup(self, desktop):
        desktop.reset(active=None)

    def expectation(self, desktop):
        return (None, None) if self.success(desktop) else (None, f"dock:{self.text}")

    def success(self, desktop):
        return desktop.active == self.text

    def spec(self):
        return {"task": self.name, "text": self.text}


class ClearTextTask(Task):
    """The editor starts with `text` in it; empty it using the right-click context menu."""

    name = "clear_text"
    level = 2

    def __init__(self, text: str):
        if not text:
            raise ValueError("clear_text needs non-empty starting text")
        self.text = text

    @property
    def instruction(self):
        return "Clear the editor with the right-click menu"

    @property
    def time_limit(self):
        return 15.0

    def setup(self, desktop):
        desktop.reset(active="editor")
        desktop.apps["editor"].text = self.text

    def expectation(self, desktop):
        if self.success(desktop):
            return None, None
        if desktop.active != "editor":
            return None, "dock:editor"
        if desktop.menu is not None and "menu:clear" in dict(desktop.menu.items):
            return None, "menu:clear"
        return None, click_target("editor:text", "right")

    def progress(self, desktop):
        if self.success(desktop):
            return 1.0
        return 0.5 if desktop.menu is not None and "menu:clear" in dict(desktop.menu.items) else 0.0

    def success(self, desktop):
        return desktop.active == "editor" and desktop.apps["editor"].text == ""

    def spec(self):
        return {"task": self.name, "text": self.text}


class CloseWindowTask(Task):
    """`text` names the app that starts open; close its window."""

    name = "close_window"
    level = 1

    def __init__(self, text: str):
        if text not in ("browser", "editor", "files"):
            raise ValueError(f"unknown app {text!r}")
        self.text = text

    @property
    def instruction(self):
        return f"Close the {self.text} window"

    @property
    def time_limit(self):
        return 12.0

    def setup(self, desktop):
        desktop.reset(active=self.text)

    def expectation(self, desktop):
        return (None, None) if self.success(desktop) else (None, "window:close")

    def success(self, desktop):
        return desktop.active is None

    def spec(self):
        return {"task": self.name, "text": self.text}


class OpenFileTask(Task):
    """Open the Files app, then the file `text`; it must end up open in the editor."""

    name = "open_file"
    level = 2

    def __init__(self, text: str):
        from environment.browser import FileManager

        names = [name for name, _ in FileManager.FILES]
        if text not in names:
            raise ValueError(f"unknown file {text!r}; choose from {names}")
        self.text, self.index = text, names.index(text)

    @property
    def instruction(self):
        return f"Open the file {self.text}"

    @property
    def time_limit(self):
        return 15.0

    def setup(self, desktop):
        desktop.reset(active=None)

    def expectation(self, desktop):
        if self.success(desktop):
            return None, None
        if desktop.active == "files":
            return None, f"files:item:{self.index}"
        return None, "dock:files"

    def progress(self, desktop):
        return 1.0 if self.success(desktop) else 0.5 * (desktop.active == "files")

    def success(self, desktop):
        editor = desktop.apps["editor"]
        return desktop.active == "editor" and editor.filename == self.text

    def spec(self):
        return {"task": self.name, "text": self.text}


class WriteNoteTask(Task):
    """Long horizon: open the editor from the dock, clear the old draft with the right-click
    menu, then type `text`. Chains a left click, a right-click, a menu choice and typing."""

    name = "write_note"
    level = 4
    OLD_DRAFT = "old draft"

    def __init__(self, text: str):
        bad = set(text) - set(TYPEABLE_CHARS)
        if bad:
            raise ValueError(f"cannot type {sorted(bad)} on the simulated keyboard")
        if self.OLD_DRAFT in text:
            raise ValueError("the note must not contain the old draft")
        self.text = text

    @property
    def instruction(self):
        return f'Replace the draft in the editor with "{self.text}"'

    @property
    def time_limit(self):
        return 20.0 + 1.0 * len(self.text)

    def setup(self, desktop):
        desktop.reset(active=None)
        desktop.apps["editor"].text = self.OLD_DRAFT

    def expectation(self, desktop):
        editor = desktop.apps["editor"]
        if self.success(desktop):
            return None, None
        if desktop.active != "editor":
            return None, "dock:editor"
        if self.OLD_DRAFT in editor.text:
            menu_has_clear = desktop.menu is not None and "menu:clear" in dict(desktop.menu.items)
            return None, "menu:clear" if menu_has_clear else click_target("editor:text", "right")
        if not editor.focused:
            return None, "editor:text"
        return _typing_expectation(editor.text, self.text), None

    def progress(self, desktop):
        editor = desktop.apps["editor"]
        if desktop.active != "editor":
            return 0.0
        if self.OLD_DRAFT in editor.text:
            return 0.1
        return 0.3 + 0.7 * _prefix_fraction(editor.text, self.text)

    def success(self, desktop):
        return desktop.active == "editor" and desktop.apps["editor"].text == self.text

    def spec(self):
        return {"task": self.name, "text": self.text}


class SwitchAppTask(Task):
    """A window is already open; switch to another app from the dock. Content is "from=>to"."""

    name = "switch_app"
    level = 1

    def __init__(self, text: str):
        src, _, dst = text.partition("=>")
        src, dst = src.strip(), dst.strip()
        for app in (src, dst):
            if app not in ("browser", "editor", "files"):
                raise ValueError(f"unknown app {app!r}")
        if src == dst:
            raise ValueError("switch_app needs two different apps")
        self.text, self.src, self.dst = text, src, dst

    @property
    def instruction(self):
        return f"Switch to the {self.dst} app"

    @property
    def time_limit(self):
        return 12.0

    def setup(self, desktop):
        desktop.reset(active=self.src)

    def expectation(self, desktop):
        return (None, None) if self.success(desktop) else (None, f"dock:{self.dst}")

    def success(self, desktop):
        return desktop.active == self.dst

    def spec(self):
        return {"task": self.name, "text": self.text}


class AppendTextTask(Task):
    """The editor already holds a short note; append `text` to the end of it."""

    name = "append_text"
    level = 2
    BASE = "note "  # only typeable characters: a learned policy may erase into it and re-type it

    def __init__(self, text: str):
        bad = set(text) - set(TYPEABLE_CHARS)
        if bad:
            raise ValueError(f"cannot type {sorted(bad)} on the simulated keyboard")
        if not text:
            raise ValueError("append_text needs a non-empty suffix")
        self.text = text
        self.target = self.BASE + text

    @property
    def instruction(self):
        return f'Add "{self.text}" to the end of the note'

    @property
    def time_limit(self):
        return 6.0 + 1.0 * len(self.target)

    def setup(self, desktop):
        desktop.reset(active="editor")
        desktop.apps["editor"].text = self.BASE

    def expectation(self, desktop):
        editor = desktop.apps["editor"]
        if desktop.active != "editor":
            return None, "dock:editor"
        if not editor.focused:
            return None, "editor:text"
        return _typing_expectation(editor.text, self.target), None

    def progress(self, desktop):
        return _prefix_fraction(desktop.apps["editor"].text, self.target)

    def success(self, desktop):
        return desktop.apps["editor"].text == self.target

    def spec(self):
        return {"task": self.name, "text": self.text}


class EditTextTask(Task):
    """The editor holds a draft with a mistake; fix it. Content is "wrong=>correct" and the
    two share a prefix, so the skill is: backspace the wrong tail, then type the right one."""

    name = "edit_text"
    level = 3

    def __init__(self, text: str):
        wrong, sep, target = text.partition("=>")
        wrong, target = wrong.strip(), target.strip()
        if not sep or not wrong or not target:
            raise ValueError('edit_text content must be "wrong=>correct"')
        bad = (set(wrong) | set(target)) - set(TYPEABLE_CHARS)
        if bad:
            raise ValueError(f"cannot type {sorted(bad)} on the simulated keyboard")
        if wrong == target:
            raise ValueError("edit_text needs the draft to differ from the target")
        self.text, self.wrong, self.target = text, wrong, target

    @property
    def instruction(self):
        return f'Correct the draft to read "{self.target}"'

    @property
    def time_limit(self):
        return 8.0 + 1.0 * (len(self.wrong) + len(self.target))

    def setup(self, desktop):
        desktop.reset(active="editor")
        desktop.apps["editor"].text = self.wrong

    def expectation(self, desktop):
        editor = desktop.apps["editor"]
        if desktop.active != "editor":
            return None, "dock:editor"
        if not editor.focused:
            return None, "editor:text"
        return _typing_expectation(editor.text, self.target), None

    def progress(self, desktop):
        return _prefix_fraction(desktop.apps["editor"].text, self.target)

    def success(self, desktop):
        return desktop.apps["editor"].text == self.target

    def spec(self):
        return {"task": self.name, "text": self.text}


class CloseViaMenuTask(Task):
    """`text` names the open app; close it with the right-click context menu (not the X)."""

    name = "close_via_menu"
    level = 2
    # A stable widget inside each app's window to right-click on.
    RC_WIDGET = {"editor": "editor:text", "files": "files:item:0", "browser": "browser:search_field"}

    def __init__(self, text: str):
        if text not in self.RC_WIDGET:
            raise ValueError(f"unknown app {text!r}")
        self.text = text

    @property
    def instruction(self):
        return f"Close the {self.text} window with the right-click menu"

    @property
    def time_limit(self):
        return 15.0

    def setup(self, desktop):
        desktop.reset(active=self.text)

    def expectation(self, desktop):
        if self.success(desktop):
            return None, None
        if desktop.active != self.text:
            return None, f"dock:{self.text}"
        if desktop.menu is not None and "menu:close" in dict(desktop.menu.items):
            return None, "menu:close"
        return None, click_target(self.RC_WIDGET[self.text], "right")

    def progress(self, desktop):
        if self.success(desktop):
            return 1.0
        return 0.5 if desktop.menu is not None and "menu:close" in dict(desktop.menu.items) else 0.0

    def success(self, desktop):
        return desktop.active is None

    def spec(self):
        return {"task": self.name, "text": self.text}


TASKS: dict[str, type[Task]] = {
    cls.name: cls
    for cls in (TypeKeyTask, OpenAppTask, CloseWindowTask, SwitchAppTask,
                TypeTextTask, ClearTextTask, OpenFileTask, AppendTextTask, CloseViaMenuTask,
                SearchTask, OpenResultTask, EditTextTask, WriteNoteTask)
}

# Disjoint train/test content, so evaluation on the "test" split measures generalisation to
# strings the policy never saw during training (every key appears in the training words).
SPLITS: dict[str, dict[str, list[str]]] = {
    "type_key": {
        "train": list("abcdefghijklmnopqrstuvwxyz0123456789"),
        "test": list("abcdefghijklmnopqrstuvwxyz0123456789"),
    },
    "type_text": {
        "train": ["quick", "brown", "fox", "jumps", "lazy", "dog", "robot", "mujoco", "pixel", "zebra",
                  "vortex", "hello world", "key 42", "a.b,c", "x-ray", "06/27", "13579", "8 hz;",
                  "note taking", "cursor", "keyboard", "friday", "sync files", "plan a", "level 3",
                  "voxel grid", "unit test", "data 99", "hot fix", "qwerty", "scroll up", "tab 7",
                  "green", "margin", "dpi 800", "left click", "wave form", "jigsaw", "proxy", "yield"],
        "test": ["arm", "mouse", "type this", "jazz", "sky", "bvqx", "2048", "web page", "click",
                 "render", "buffer 5", "quartz", "fix me", "night owl", "vector"],
    },
    "search": {
        "train": ["robotics", "mujoco tutorial", "pasta recipe", "weather today", "diffusion policy",
                  "python lists", "travel tokyo", "reinforcement learning", "best keyboards",
                  "coffee near me", "sql joins", "linux kernel", "guitar chords", "tax deadline",
                  "cheap flights", "world cup", "git rebase", "healthy lunch", "solar panels",
                  "unit testing"],
        "test": ["robotics research papers", "mouse control", "vision transformer", "imitation learning",
                 "quantum computing", "home workout", "stock market", "machine vision", "noise cancelling",
                 "climate data"],
    },
    "open_result": {
        "train": ["mujoco tutorial", "pasta recipe", "weather today"],
        "test": ["robotics research papers", "mouse control"],
    },
    "open_app": {"train": ["browser", "editor", "files"], "test": ["browser", "editor", "files"]},
    "close_window": {"train": ["browser", "editor"], "test": ["files"]},
    "switch_app": {
        "train": ["editor=>browser", "browser=>editor", "files=>editor", "editor=>files", "browser=>files"],
        "test": ["files=>browser", "editor=>browser", "browser=>editor"],
    },
    "open_file": {"train": ["notes.txt", "todo.txt", "ideas.txt"], "test": ["papers.txt", "readme.txt"]},
    "close_via_menu": {"train": ["editor", "browser"], "test": ["files"]},
    "append_text": {
        "train": ["buy milk", "call bob", "ship it", "pay rent", "stand up 9am", "review pr",
                  "book flight", "walk dog", "fix typo", "send draft", "lunch at 1", "water plants",
                  "read paper", "merge main", "backup data"],
        "test": ["email tom", "renew pass", "sign form", "test build", "order parts", "plan trip",
                 "log hours", "clean desk"],
    },
    "write_note": {
        "train": ["meeting at noon", "buy milk", "robot demo", "call bob 5pm", "draft two",
                  "ship on friday", "pay invoice 7", "stand up at 9", "review the pr", "book a room",
                  "water the plants", "update readme", "charge laptop", "reply to sam", "file taxes"],
        "test": ["send report", "lab at 9", "fix bug 12", "renew license", "order cables",
                 "plan the demo", "log the hours", "clean the lab"],
    },
    "clear_text": {
        "train": ["meeting notes", "draft 1", "hello there", "todo: buy milk", "x", "old plan",
                  "scratch pad", "notes from monday", "temp text", "ignore this", "first attempt",
                  "random stuff", "to delete", "placeholder", "wip draft"],
        "test": ["shopping list", "quick note 42", "abc", "stale draft", "remove me",
                 "yesterday notes", "junk text", "clear this"],
    },
    "edit_text": {
        "train": ["meeting at 10=>meeting at 11", "call bob=>call tom", "buy milk=>buy eggs",
                  "draft one=>draft two", "ship friday=>ship monday", "room 3=>room 7",
                  "due may 1=>due may 9", "fix bug 4=>fix bug 8", "plan a=>plan b",
                  "lunch at 1=>lunch at 2", "page 12=>page 21", "sam called=>sam emailed"],
        "test": ["test build 2=>test build 5", "stand up 9=>stand up 8", "order 6 parts=>order 9 parts",
                 "level one=>level two", "hello bob=>hello sam", "pay on 3=>pay on 8",
                 "demo at 4=>demo at 6", "note draft a=>note draft z"],
    },
}


def make_task(name: str, text: str | None = None, **kwargs) -> Task:
    if name not in TASKS:
        raise ValueError(f"unknown task {name!r}; choose from {sorted(TASKS)}")
    if text is None:
        text = SPLITS[name]["test"][0]
    return TASKS[name](text, **kwargs)


def sample_task(name: str, split: str, rng: np.random.Generator) -> Task:
    options = SPLITS[name][split]
    return make_task(name, options[int(rng.integers(len(options)))])


# ---------------------------------------------------------------------------- manager
@dataclass
class TaskStatus:
    success: bool
    timeout: bool
    progress: float
    reward: float

    @property
    def done(self) -> bool:
        return self.success or self.timeout


@dataclass
class TaskManager:
    """Owns the current task: success checks, reward and event bookkeeping."""

    desktop: Desktop
    task: Task | None = None
    events: list[UIEvent] = field(default_factory=list)
    time_scale: float = 1.0  # multiplies every task's time limit (1.5 under realistic physics)

    def reset(self, task: Task, time: float = 0.0) -> None:
        self.task = task
        task.setup(self.desktop)
        self.start_time = time
        self.events = []
        self.wrong_keys = 0
        self.failed_clicks = 0
        self.success_time: float | None = None
        self._last_progress = task.progress(self.desktop)
        self._new_errors = 0

    def expectation(self) -> tuple[str | None, str | None]:
        return self.task.expectation(self.desktop)

    def record(self, events: list[UIEvent]) -> None:
        for ev in events:
            self.events.append(ev)
            if not ev.correct:
                self._new_errors += 1
                if ev.kind == "key":
                    self.wrong_keys += 1
                else:
                    self.failed_clicks += 1

    def evaluate(self, time: float) -> TaskStatus:
        success = self.task.success(self.desktop)
        if success and self.success_time is None:
            self.success_time = time - self.start_time
        progress = self.task.progress(self.desktop)
        reward = (progress - self._last_progress) + (1.0 if success else 0.0) - 0.1 * self._new_errors
        self._last_progress, self._new_errors = progress, 0
        timeout = not success and time - self.start_time >= self.task.time_limit * self.time_scale
        return TaskStatus(success, timeout, progress, reward)

    def features(self) -> dict:
        """Task-state observation: what to type / click next, with which mouse button, and
        where the target is on screen."""
        char, click = self.expectation()
        widget, button = split_click(click) if click else (None, None)
        rect = self.desktop.widget_rect(widget) if widget else None
        return {
            "expected_char": char,
            "click_target": click,
            "click_button": button,
            "click_target_px": rect.center if rect else None,
        }
