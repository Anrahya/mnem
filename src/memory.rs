//! Mnem as a library, for a harness that embeds it instead of running the
//! `mnem` command: Renoa's `renoa.memory` plugin, first.
//!
//! [`Memory`] is one notebook. Every call is synchronous and blocking, takes
//! the current time as an argument when it needs one, and never calls a
//! model. Work that needs a model comes in two halves: a job (a prompt and
//! the id of what it is for), which the harness sends to its model however
//! it likes, and an apply, which checks the answer before anything touches
//! disk. A stale job is refused with [`MemoryError::Conflict`], and an apply
//! retried after it succeeded settles without writing twice. While a dream
//! runs, another is refused with [`MemoryError::Busy`]; ask again later.
//!
//! Notes carry their author as a leading `[by <author>]`, so several agents
//! can share one notebook and the notebook format stays OptMem's.
//!
//! One driver per notebook runs the summarizer: this library or the `mnem`
//! command's background runs, not both. Two drivers stay correct, since
//! every summary is saved under the notebook's lock, but they can waste
//! model calls on the same block.

use std::collections::VecDeque;
use std::error::Error;
use std::fmt;
use std::io;
use std::path::Path;
use std::path::PathBuf;

use jiff::civil::DateTime;
use regex::RegexBuilder;

use crate::compactor;
use crate::compactor::SummaryId;
use crate::compactor::SummaryJob;
use crate::config::Config;
use crate::cover;
use crate::day::Day;
use crate::dream;
use crate::dream::DreamId;
use crate::dream::DreamJob;
use crate::dream::Prepared;
use crate::dream::Trigger;
use crate::fired;
use crate::heartbeat::Agenda;
use crate::heartbeat::NudgeInput;
use crate::heartbeat::SessionNudgeInput;
use crate::index::TagIndex;
use crate::mind;
use crate::mind::Mind;
use crate::mind::Nudge;
use crate::model::Answer;
use crate::notebook;
use crate::notebook::Notebook;
use crate::notebook::NotebookError;
use crate::pass;
use crate::pass::PassInput;
use crate::record::Note;
use crate::simhash;
use crate::span::Span;
use crate::tags;
use crate::text;
use crate::text::TEXT_MAX;
use crate::text::Text;
use crate::text::TextError;

/// How large a compiled `recall` pattern may grow, which bounds the time
/// compiling it takes. `\w` covers all of Unicode, so `\w{50}` fits and
/// `\w{100}` does not; ordinary patterns are far smaller.
pub(crate) const RECALL_REGEX_BYTES: usize = 4 << 20;

/// How many of the latest notes a new note is compared with to spot a
/// repeat, so writing a note stays fast however long the log grows.
pub(crate) const REPEAT_WINDOW: u64 = 4096;

/// The longest author name, in bytes.
pub const AUTHOR_MAX: usize = 32;

/// The longest note a new notebook takes, in bytes, its `[by …]` prefix
/// included. A notebook's `config` may lower it; [`Memory::entry_chars`]
/// gives the limit in force.
pub const ENTRY_CHARS: usize = TEXT_MAX;

/// One notebook, opened for a harness.
#[derive(Debug)]
pub struct Memory {
    notebook: Notebook,
    /// False when opened with [`Memory::open_read_only`].
    writable: bool,
}

/// Why a call failed.
#[derive(Debug)]
pub enum MemoryError {
    /// The call or its input was wrong; `message` says what, and what a
    /// correct call looks like. Meant for the agent.
    Invalid { message: String },
    /// The job is stale: the notebook moved on since it was made. Ask for
    /// the current job.
    Conflict { message: String },
    /// Another process is doing the same work on this notebook, such as a
    /// dream; ask again later. Nothing was changed.
    Busy { message: String },
    /// A file in the notebook cannot be read as Mnem wrote it.
    Corrupt { path: PathBuf, detail: String },
    /// A file operation failed.
    Io { path: PathBuf, source: io::Error },
}

/// What writing a note did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoteOutcome {
    /// The new note's id.
    pub id: u64,
    /// Things the agent should know, such as a note it nearly repeats.
    pub warnings: Vec<String>,
    /// How many summaries are due now; when above zero, ask for
    /// [`Memory::compaction_job`].
    pub summaries_due: u64,
}

/// A note as the harness sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoteView {
    /// The note's id.
    pub id: u64,
    /// The day it was written, `YYYY-MM-DD`.
    pub written: String,
    /// The day it says it happened, from an `[on …]` tag.
    pub happened: Option<String>,
    /// The agent that wrote it, from its `[by …]` prefix.
    pub author: Option<String>,
    /// Its text, without the author prefix.
    pub text: String,
    /// The newest note that corrects it, if any.
    pub superseded_by: Option<u64>,
}

/// One line of a zoomed block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Entry {
    /// A single note.
    Note(NoteView),
    /// A block of notes, by its summary; `None` while it is not written yet.
    Summary { block: Span, text: Option<String> },
}

/// MIND.md, read for a session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MindView {
    /// A digest of the file, in hex: it changes only when the file does.
    pub revision: String,
    /// The file as written.
    pub text: String,
    /// The file parsed.
    pub mind: Mind,
}

/// A rendering of MIND.md and its revision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MindText {
    /// A digest of `text`, in hex: it changes only when `text` does.
    pub revision: String,
    /// The rendered text.
    pub text: String,
}

impl MindView {
    /// MIND.md without its Nudges section, for agents that talk with the
    /// user but do not act on nudges. Its revision is its own, so a change to
    /// the nudges alone leaves it as it was.
    pub fn without_nudges(&self) -> MindText {
        let text = mind::render_without_nudges(&self.mind);
        MindText {
            revision: revision(&text),
            text,
        }
    }
}

/// What the heartbeat should schedule, as of a time. Fired and stale items
/// are left out, and two items for one intent never both appear.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AgendaView {
    /// Items due at a time, earliest first, overdue ones included. Key a
    /// schedule on `(id, due)`.
    pub timed: Vec<Nudge>,
    /// Items for the start of the next session.
    pub next_session: Vec<Nudge>,
    /// Items waiting for a named event.
    pub events: Vec<Nudge>,
    /// What could not be read, such as a MIND.md that does not parse.
    pub problems: Vec<String>,
}

/// What [`Memory::nudge_run`] hands the harness for one run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NudgeRun {
    /// The message to run as the agent's turn.
    pub message: String,
    /// Whether to show the agent's reply to the user. A quiet item is
    /// prepared without telling them, and its message says so.
    pub notify: bool,
}

/// What [`Memory::next_session_run`] hands the harness for one handoff.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionNudgeRun {
    /// The message to inject into the session turn or run quietly.
    pub message: String,
    /// The ids of the items included in `message`, capped at
    /// [`crate::heartbeat::BRIEF_MAX`]. Pass each to
    /// [`Memory::record_fired`] with `due: None` once the turn settles.
    pub ids: Vec<String>,
    /// Whether this handoff is for the user (`true`) or quiet background
    /// preparation (`false`).
    pub notify: bool,
}

/// A marker for what [`Memory::agenda`] reads: the notes, MIND.md and the
/// fired ledger. While it stays the same, so does the agenda, except that
/// items go stale as time passes; [`Memory::nudge_run`] leaves those out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgendaStamp {
    notes: u64,
    mind: String,
    fired: String,
}

impl Memory {
    /// Creates the notebook at `dir` if it does not exist, and opens it.
    pub fn create(dir: &Path) -> Result<Self, MemoryError> {
        Ok(Self {
            notebook: Notebook::init(dir).map_err(|error| opening(dir, error))?,
            writable: true,
        })
    }

    /// Writes the first note to the notebook at `dir`, creating the notebook
    /// only once the note is known to be valid: a refused note leaves no
    /// notebook behind. On an existing notebook it is [`Memory::note`]. An
    /// I/O failure after the notebook was created can leave it empty.
    pub fn create_with_note(
        dir: &Path,
        author: &str,
        text: &str,
        now: DateTime,
    ) -> Result<(Self, NoteOutcome), MemoryError> {
        if !Notebook::exists(dir) {
            // A `config` placed before the first note sets the limit.
            let config =
                Config::read(dir).map_err(|error| opening(dir, NotebookError::Config(error)))?;
            checked_note(author, text, config.entry_chars(), 0, now)?;
        }
        let memory = Self::create(dir)?;
        let outcome = memory.note(author, text, now)?;
        Ok((memory, outcome))
    }

    /// Opens the existing notebook at `dir`.
    pub fn open(dir: &Path) -> Result<Self, MemoryError> {
        Ok(Self {
            notebook: Notebook::open(dir).map_err(|error| opening(dir, error))?,
            writable: true,
        })
    }

    /// Opens the existing notebook at `dir` for reading only: opening
    /// creates nothing, and calls that write are refused with
    /// [`MemoryError::Invalid`].
    pub fn open_read_only(dir: &Path) -> Result<Self, MemoryError> {
        Ok(Self {
            notebook: Notebook::open_read_only(dir).map_err(|error| opening(dir, error))?,
            writable: false,
        })
    }

    /// The notebook's directory.
    pub fn dir(&self) -> &Path {
        self.notebook.dir()
    }

    /// The longest note this notebook takes, in bytes, its `[by …]` prefix
    /// included.
    pub fn entry_chars(&self) -> usize {
        self.notebook.config().entry_chars()
    }

    /// Writes `text` as a note by `author`, dated `now`. Its tags are checked
    /// strictly; the author prefix counts toward the note's length limit.
    pub fn note(
        &self,
        author: &str,
        text: &str,
        now: DateTime,
    ) -> Result<NoteOutcome, MemoryError> {
        self.writable()?;
        let (text, found, day) =
            checked_note(author, text, self.entry_chars(), self.notebook.len()?, now)?;
        let print = simhash::fingerprint(strip_author(text.as_str()).1);
        let id = self.notebook.append(&[(day, text)])?;
        let mut warnings = Vec::new();
        if let Some(print) = print
            && let Some(similar) = repeat_of(&self.notebook, id, print, &found.updates)?
        {
            warnings.push(format!(
                "It nearly repeats #{}: {}. Before noting, recall shows what is already there.",
                similar.id, similar.text
            ));
        }
        let notes = id.checked_add(1).ok_or(NotebookError::Overflow)?;
        Ok(NoteOutcome {
            id,
            warnings,
            summaries_due: self.notebook.pending_count(notes)?,
        })
    }

    /// The latest `limit` notes whose `#<id> <day> <text>` line matches
    /// `pattern` (Rust regex syntax, case-insensitive), oldest first.
    pub fn recall(&self, pattern: &str, limit: usize) -> Result<Vec<NoteView>, MemoryError> {
        let regex = RegexBuilder::new(pattern)
            .case_insensitive(true)
            .size_limit(RECALL_REGEX_BYTES)
            .build()
            .map_err(|error| {
                invalid(format!(
                    "Bad pattern: {error}. Patterns use Rust regex syntax, which has no lookaround or backreferences."
                ))
            })?;
        let index = TagIndex::build(&self.notebook, 0, u64::MAX)?;
        let mut kept: VecDeque<Note> = VecDeque::new();
        for note in self.notebook.scan()? {
            let note = note?;
            if !regex.is_match(&note.line()) {
                continue;
            }
            kept.push_back(note);
            if kept.len() > limit {
                kept.pop_front();
            }
        }
        let mut found = Vec::new();
        for note in kept {
            found.push(view(&index, note));
        }
        Ok(found)
    }

    /// The two halves of `block`: notes, or summaries of smaller blocks.
    pub fn zoom(&self, block: Span) -> Result<Vec<Entry>, MemoryError> {
        let notes = self.notebook.len()?;
        if block.lo() >= notes {
            return Err(invalid(format!(
                "#{block} starts past the end of the notebook, which holds {notes} notes."
            )));
        }
        let index = TagIndex::build(&self.notebook, block.lo(), notes)?;
        let mut entries = Vec::new();
        if let Some((first, second)) = block.halves() {
            for half in [first, second] {
                if half.lo() >= notes {
                    continue;
                }
                if half.is_note() {
                    entries.push(Entry::Note(view(&index, self.notebook.note(half.lo())?)));
                } else {
                    entries.push(Entry::Summary {
                        block: half,
                        text: self.notebook.summary(half)?,
                    });
                }
            }
        }
        Ok(entries)
    }

    /// The whole notebook in a bounded view, oldest first: summaries for
    /// older blocks, the latest notes in full. A summary not written yet is
    /// marked so; [`Memory::compaction_job`] writes it.
    pub fn wake(&self) -> Result<String, MemoryError> {
        let notes = self.notebook.len()?;
        if notes == 0 {
            return Ok("The notebook is empty.".to_owned());
        }
        let spans = cover::cover(notes, self.notebook.config().wake_lines())
            .map_err(|error| invalid(error.to_string()))?;
        let mut first_note = notes;
        for span in &spans {
            if span.is_note() {
                first_note = first_note.min(span.lo());
            }
        }
        let index = TagIndex::build(&self.notebook, first_note, notes)?;
        let mut lines = Vec::new();
        for span in spans {
            if span.is_note() {
                lines.push(index.shown(&self.notebook.note(span.lo())?));
                continue;
            }
            lines.push(match self.notebook.summary(span)? {
                Some(summary) => format!("#{span} {summary}"),
                None => format!("#{span} (not summarized yet; zoom in to read it)"),
            });
        }
        Ok(lines.join("\n"))
    }

    /// How many notes the notebook holds, which is also the id the next note
    /// gets. A note pass records it when its range begins.
    pub fn len(&self) -> Result<u64, MemoryError> {
        Ok(self.notebook.len()?)
    }

    /// Whether the notebook holds no notes yet.
    pub fn is_empty(&self) -> Result<bool, MemoryError> {
        Ok(self.len()? == 0)
    }

    /// The message that starts a note pass: its instructions, the range to
    /// review, the notes written since `input.since_note` (at most
    /// [`pass::NOTED_MAX`], the newest) and the harness's automations.
    /// [`pass::due`] says when to run one.
    pub fn note_pass(&self, input: &PassInput<'_>) -> Result<String, MemoryError> {
        let notes = self.notebook.len()?;
        if input.since_note > notes {
            return Err(invalid(format!(
                "the pass starts at note #{}, but the notebook holds {notes} notes",
                input.since_note
            )));
        }
        let today = pass::day(input.now);
        if input.day != today && Some(input.day) != today.yesterday().ok() {
            return Err(invalid(format!(
                "the pass counts against {}, but at {} only {today} or the day before can",
                input.day,
                fired::minutes(input.now)
            )));
        }
        let max = u64::try_from(pass::NOTED_MAX).unwrap_or(u64::MAX);
        let first = input.since_note.max(notes.saturating_sub(max));
        let mut index = TagIndex::default();
        let mut kept = Vec::new();
        for note in self.notebook.scan_from(first)? {
            let note = note?;
            if note.id >= notes {
                break;
            }
            index.add(&note);
            kept.push(note);
        }
        let mut noted = Vec::new();
        for note in &kept {
            noted.push(index.shown(note));
        }
        let earlier = first.saturating_sub(input.since_note);
        Ok(pass::message(input, &noted, earlier))
    }

    /// MIND.md, if Dream has written one.
    pub fn mind(&self) -> Result<Option<MindView>, MemoryError> {
        let Some(text) = dream::read_mind(self.dir())? else {
            return Ok(None);
        };
        let (mind, _) = mind::parse(&text).map_err(|missing| MemoryError::Corrupt {
            path: self.dir().join(mind::FILE),
            detail: missing.to_string(),
        })?;
        Ok(Some(MindView {
            revision: revision(&text),
            text,
            mind,
        }))
    }

    /// The next summary due, if any: send its prompt to a model, then pass
    /// the answer to [`Memory::apply_compaction`].
    pub fn compaction_job(&self) -> Result<Option<SummaryJob>, MemoryError> {
        self.writable()?;
        match compactor::next_job(&self.notebook)? {
            compactor::Next::Done => Ok(None),
            compactor::Next::Job(job) => Ok(Some(job)),
            compactor::Next::Blank { block, half } => Err(MemoryError::Corrupt {
                path: self.dir().join("TREE"),
                detail: format!(
                    "#{block} is built from #{half}, whose summary record is empty; forget #{half} to have it written again"
                ),
            }),
        }
    }

    /// Checks the model's `answer` to the summary job `id` and saves it, or
    /// returns the job to send next when the line was too long.
    pub fn apply_compaction(
        &self,
        id: &SummaryId,
        answer: Answer,
    ) -> Result<compactor::Applied, MemoryError> {
        self.writable()?;
        compactor::apply(&self.notebook, id, answer).map_err(|error| match error {
            compactor::ApplyError::Stale(message) => MemoryError::Conflict { message },
            compactor::ApplyError::Invalid(message) => MemoryError::Invalid { message },
            compactor::ApplyError::Notebook(error) => error.into(),
        })
    }

    /// The dream due as of `now` for `trigger`, or `None` when too few notes
    /// are new; then MIND.md is only re-checked, without a model. `user` is
    /// the user's own profile (USER.md), which the dream reads but never
    /// repeats.
    pub fn dream_job(
        &self,
        trigger: Trigger,
        user: Option<&str>,
        now: DateTime,
    ) -> Result<Option<DreamJob>, MemoryError> {
        self.writable()?;
        match dream::job(&self.notebook, trigger, user, now)? {
            Prepared::Tidied { .. } => Ok(None),
            Prepared::Job(job) => Ok(Some(job)),
            Prepared::Busy => Err(dreaming()),
        }
    }

    /// Checks the model's `answer` to the dream `id`, and if it holds up,
    /// replaces MIND.md. A rejected or declined answer counts toward
    /// Dream's give-up rule and changes nothing else, so pass
    /// [`Answer::Declined`] only when the model declined; when it could not
    /// be reached, do not apply at all.
    pub fn apply_dream(
        &self,
        id: &DreamId,
        answer: Answer,
        now: DateTime,
    ) -> Result<dream::Report, MemoryError> {
        self.writable()?;
        dream::apply(&self.notebook, id, answer, now).map_err(|error| match error {
            dream::ApplyError::Stale(message) => MemoryError::Conflict { message },
            dream::ApplyError::Busy => dreaming(),
            dream::ApplyError::Notebook(error) => error.into(),
        })
    }

    /// Forgets the summary of `block` and every summary built on it, so they
    /// are written again. Returns the blocks forgotten. Notes are never
    /// forgotten.
    pub fn forget(&self, block: Span) -> Result<Vec<Span>, MemoryError> {
        self.writable()?;
        Ok(self.notebook.forget(block)?)
    }

    /// Everything the heartbeat should schedule as of `now`.
    pub fn agenda(&self, now: DateTime) -> Result<AgendaView, MemoryError> {
        let agenda = Agenda::read(&self.notebook)?;
        let owned = |items: Vec<&Nudge>| items.into_iter().cloned().collect::<Vec<Nudge>>();
        let timed = owned(agenda.timed(now));
        let next_session = owned(agenda.for_session(now));
        let events = owned(agenda.waiting(now));
        Ok(AgendaView {
            timed,
            next_session,
            events,
            problems: agenda.problems,
        })
    }

    /// A marker that changes whenever what [`Memory::agenda`] reads does,
    /// and costs far less than the agenda: compare it with the last one
    /// before asking for the agenda again.
    pub fn agenda_stamp(&self) -> Result<AgendaStamp, MemoryError> {
        let mind = match dream::read_mind(self.dir()) {
            Ok(Some(text)) => revision(&text),
            Ok(None) => String::new(),
            // The agenda lists no nudges from a file this large, whatever
            // it holds.
            Err(error @ NotebookError::TooLarge { .. }) => error.to_string(),
            Err(error) => return Err(error.into()),
        };
        let mut ledger = String::new();
        for entry in fired::read(self.dir())? {
            ledger.push_str(&fired::line(&entry));
            ledger.push('\n');
        }
        Ok(AgendaStamp {
            notes: self.notebook.len()?,
            mind,
            fired: revision(&ledger),
        })
    }

    /// What a one-time run of the timed item `input.id`, due at
    /// `input.due`, sends to the agent, or `None` when the item is no longer
    /// to fire at `input.now`: it fired, went stale, or a later dream or
    /// note dropped it or moved it to another time. A run a little before
    /// its due time still gets the message.
    ///
    /// Call [`Memory::record_fired`] once the run is kept, so it does not
    /// come again. Until then a second run of the same item gets the
    /// message too, so run one item at a time.
    pub fn nudge_run(&self, input: &NudgeInput<'_>) -> Result<Option<NudgeRun>, MemoryError> {
        checked_item_id(input.id)?;
        let agenda = Agenda::read(&self.notebook)?;
        let Some(item) = agenda.live_timed(input.id, minute(input.due), input.now) else {
            return Ok(None);
        };
        Ok(Some(NudgeRun {
            message: agenda.run_message(&self.notebook, item, input.note_tool)?,
            notify: item.notify,
        }))
    }

    /// What a handoff of live `next session` items matching `input.notify`
    /// sends to the agent, or `None` when none match at `input.now` (no
    /// matching items exist, or all have fired or gone stale).
    ///
    /// At most [`crate::heartbeat::BRIEF_MAX`] items are included per call.
    /// Call [`Memory::record_fired`] with `(id, None, at)` for each returned
    /// id once the turn settles, so items are not handed over twice; until
    /// then another call returns the same items.
    pub fn next_session_run(
        &self,
        input: &SessionNudgeInput<'_>,
    ) -> Result<Option<SessionNudgeRun>, MemoryError> {
        let agenda = Agenda::read(&self.notebook)?;
        let (items, rest) = agenda.session_items(input.now, input.notify);
        let Some(message) = agenda.session_run_message(&self.notebook, &items, rest, input)? else {
            return Ok(None);
        };
        let mut ids = Vec::with_capacity(items.len());
        for item in &items {
            ids.push(item.id.clone());
        }
        Ok(Some(SessionNudgeRun {
            message,
            ids,
            notify: input.notify,
        }))
    }

    /// Records that the item `id`, due at `due` if it is timed, was handed to
    /// the agent at `at`, so it does not fire again. Times count to the
    /// minute, so recording the same item and due time again, as a retry
    /// after a crash does, changes nothing.
    pub fn record_fired(
        &self,
        id: &str,
        due: Option<DateTime>,
        at: DateTime,
    ) -> Result<(), MemoryError> {
        self.writable()?;
        checked_item_id(id)?;
        // The ledger keeps minutes; compare and record at that precision.
        let due = due.map(minute);
        let at = minute(at);
        let held = fired::hold(self.dir())?;
        let ledger = fired::read(self.dir())?;
        let agenda = Agenda::read(&self.notebook)?;
        let entries = agenda.expand_handed(&[(id.to_owned(), due)]);
        let mut pending = Vec::new();
        for (entry_id, entry_due) in entries {
            if !ledger
                .iter()
                .any(|entry| entry.id == entry_id && entry.due == entry_due)
            {
                pending.push((entry_id, entry_due));
            }
        }
        if pending.is_empty() {
            return Ok(());
        }
        fired::record(&held, self.dir(), &pending, at, |entry| {
            agenda.still_needed(entry, at)
        })?;
        Ok(())
    }

    fn writable(&self) -> Result<(), MemoryError> {
        if self.writable {
            return Ok(());
        }
        Err(invalid(format!(
            "{} was opened read-only; open it with Memory::open to write.",
            self.dir().display()
        )))
    }
}

/// A note by `author` checked for a notebook that takes `limit` bytes and
/// holds `before` notes: its full text, its tags and its day.
fn checked_note(
    author: &str,
    text: &str,
    limit: usize,
    before: u64,
    now: DateTime,
) -> Result<(Text, tags::Tags, Day), MemoryError> {
    let author = checked_author(author)?;
    if text.trim_matches(text::is_python_space).is_empty() {
        return Err(invalid(note_problem(&TextError::Empty, limit)));
    }
    let full = format!("[by {author}] {text}");
    let text = Text::try_new(&full, limit).map_err(|error| invalid(note_problem(&error, limit)))?;
    let found = checked_tags(text.as_str(), before).map_err(invalid)?;
    let day = Day::try_new(&now.date().to_string())
        .map_err(|_not_a_day| invalid(format!("{now} cannot date a note")))?;
    Ok((text, found, day))
}

fn checked_item_id(id: &str) -> Result<(), MemoryError> {
    if id.is_empty() || id.contains(char::is_whitespace) {
        return Err(invalid(format!(
            "{id:?} is not an item id: use the id from the agenda, such as \"call-mom\" or \"r12\"."
        )));
    }
    Ok(())
}

fn revision(text: &str) -> String {
    format!("{:016x}", simhash::fnv1a(text))
}

/// `text` split into its author and the rest, when it starts `[by <author>] `.
pub fn strip_author(text: &str) -> (Option<&str>, &str) {
    let Some(rest) = text.strip_prefix("[by ") else {
        return (None, text);
    };
    match rest.split_once("] ") {
        Some((author, rest)) if checked_author(author).is_ok() => (Some(author), rest),
        _ => (None, text),
    }
}

fn checked_author(author: &str) -> Result<&str, MemoryError> {
    let bad = author.is_empty()
        || author.len() > AUTHOR_MAX
        || author.trim() != author
        || author.contains(['[', ']'])
        || author.contains(char::is_control);
    if bad {
        return Err(invalid(format!(
            "{author:?} cannot be an author: use the agent's name, 1 to {AUTHOR_MAX} bytes, without brackets or line breaks."
        )));
    }
    Ok(author)
}

/// An error opening the notebook at `dir`, with the config file's full path.
fn opening(dir: &Path, error: NotebookError) -> MemoryError {
    if matches!(error, NotebookError::Config(_)) {
        return MemoryError::Corrupt {
            path: dir.join("config"),
            detail: error.to_string(),
        };
    }
    error.into()
}

fn view(index: &TagIndex, note: Note) -> NoteView {
    let tags = tags::parse_lenient(&note.text);
    let (author, text) = strip_author(&note.text);
    NoteView {
        id: note.id,
        happened: tags.happened.map(|day| day.as_str().to_owned()),
        author: author.map(str::to_owned),
        text: text.to_owned(),
        superseded_by: index.superseded_by(note.id),
        written: note.day,
    }
}

fn note_problem(error: &TextError, limit: usize) -> String {
    match error {
        TextError::Empty => "The note is empty; write one line.".to_owned(),
        TextError::MultiLine { .. } => "A note is one line; remove the line breaks.".to_owned(),
        TextError::TooLong { .. } => format!(
            "The note, with its [by …] prefix, is over {limit} bytes; shorten it or split it into two notes."
        ),
    }
}

fn minute(time: DateTime) -> DateTime {
    time.with()
        .second(0)
        .subsec_nanosecond(0)
        .build()
        .unwrap_or(time)
}

fn dreaming() -> MemoryError {
    MemoryError::Busy {
        message: "another dream is running on this notebook; ask again when it ends".to_owned(),
    }
}

fn invalid(message: impl Into<String>) -> MemoryError {
    MemoryError::Invalid {
        message: message.into(),
    }
}

/// The tags of a note about to be written when `before` notes exist, or why
/// they are wrong.
pub(crate) fn checked_tags(text: &str, before: u64) -> Result<tags::Tags, String> {
    let found = tags::parse(text).map_err(|error| error.to_string())?;
    for target in &found.updates {
        if *target >= before {
            let held = if before == 1 {
                "1 note".to_owned()
            } else {
                format!("{before} notes")
            };
            return Err(format!(
                "[updates #{target}] names a note that is not written yet; the notebook holds {held} before this one."
            ));
        }
    }
    Ok(found)
}

/// The newest of the [`REPEAT_WINDOW`] notes before `id` that note `id`,
/// whose fingerprint is `print`, nearly repeats. Notes it corrects, and
/// notes already superseded, do not count: saying again what was
/// corrected away is news.
pub(crate) fn repeat_of(
    notebook: &Notebook,
    id: u64,
    print: u64,
    corrects: &[u64],
) -> Result<Option<Note>, NotebookError> {
    let mut index = TagIndex::default();
    let mut near = Vec::new();
    for note in notebook.scan_from(id.saturating_sub(REPEAT_WINDOW))? {
        let note = note?;
        if note.id >= id {
            break;
        }
        index.add(&note);
        if corrects.contains(&note.id) {
            continue;
        }
        if let Some(other) = simhash::fingerprint(strip_author(&note.text).1)
            && simhash::distance(print, other) <= simhash::NEAR
        {
            near.push(note);
        }
    }
    Ok(near
        .into_iter()
        .rev()
        .find(|note| index.superseded_by(note.id).is_none()))
}

impl From<NotebookError> for MemoryError {
    fn from(error: NotebookError) -> Self {
        match error {
            NotebookError::Io { path, source } => Self::Io { path, source },
            NotebookError::Missing { dir } => Self::Io {
                source: io::Error::new(io::ErrorKind::NotFound, "no notebook here"),
                path: dir,
            },
            NotebookError::Corrupt { ref path, .. } => Self::Corrupt {
                path: path.clone(),
                detail: error.to_string(),
            },
            NotebookError::TooLarge { path, limit } => Self::Corrupt {
                path,
                detail: notebook::too_large(limit),
            },
            NotebookError::Config(_) => Self::Corrupt {
                path: PathBuf::from("config"),
                detail: error.to_string(),
            },
            NotebookError::OutOfRange { .. }
            | NotebookError::BackwardRange { .. }
            | NotebookError::BeyondLog { .. }
            | NotebookError::NotABlock { .. }
            | NotebookError::Overflow => Self::Invalid {
                message: error.to_string(),
            },
        }
    }
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid { message } | Self::Conflict { message } | Self::Busy { message } => {
                f.write_str(message)
            }
            Self::Corrupt { path, detail } => write!(f, "{}: {detail}", path.display()),
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
        }
    }
}

impl Error for MemoryError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Invalid { .. }
            | Self::Conflict { .. }
            | Self::Busy { .. }
            | Self::Corrupt { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use jiff::civil::DateTime;

    use super::Entry;
    use super::Memory;
    use super::MemoryError;
    use crate::compactor::Applied;
    use crate::dream;
    use crate::dream::Outcome;
    use crate::dream::Trigger;
    use crate::heartbeat::NudgeInput;
    use crate::heartbeat::SessionNudgeInput;
    use crate::mind::When;
    use crate::model::Answer;
    use crate::pass;
    use crate::pass::PassInput;
    use crate::pass::PassTools;
    use crate::pass::Scheduled;
    use crate::span::Span;
    use crate::tags;
    use crate::testing::Scratch;

    fn at(raw: &str) -> DateTime {
        tags::date_time(raw).expect("a valid time")
    }

    fn block(raw: &str) -> Span {
        Span::parse_block(raw).expect("a valid block")
    }

    fn reply(text: &str) -> Answer {
        Answer::Reply(text.to_owned())
    }

    /// A notebook with `notes`, each `(time, author, text)`.
    fn memory(scratch: &Scratch, notes: &[(&str, &str, &str)]) -> Memory {
        let memory = Memory::create(&scratch.path).expect("a new notebook");
        for (time, author, text) in notes {
            memory
                .note(author, text, at(time))
                .expect("the note is saved");
        }
        memory
    }

    #[test]
    fn notes_carry_their_author_and_are_checked() {
        let scratch = Scratch::new();
        let memory = memory(&scratch, &[]);
        let first = memory
            .note(
                "Arcee",
                "Lives in Mumbai [on 2026-10-01]",
                at("2026-10-28T09:00"),
            )
            .expect("saved");
        assert_eq!(first.id, 0, "the first note");
        let second = memory
            .note(
                "Scout",
                "[updates #0] Moved to Delhi",
                at("2026-10-30T09:00"),
            )
            .expect("saved");
        assert_eq!(
            second.summaries_due, 1,
            "two notes make a block to summarize"
        );
        let found = memory.recall("mumbai|delhi", 10).expect("recall");
        let first_view = found.first().expect("the first note");
        assert_eq!(
            first_view.author.as_deref(),
            Some("Arcee"),
            "author parsed back"
        );
        assert_eq!(
            first_view.text, "Lives in Mumbai [on 2026-10-01]",
            "text without the prefix"
        );
        assert_eq!(first_view.written, "2026-10-28", "dated by now");
        assert_eq!(
            first_view.happened.as_deref(),
            Some("2026-10-01"),
            "happened from the tag"
        );
        assert_eq!(first_view.superseded_by, Some(1), "corrected by #1");
        assert_eq!(
            memory.recall(".", 1).expect("recall").len(),
            1,
            "limit keeps the latest"
        );
        for (author, text) in [("", "x"), ("a]b", "x"), ("Arcee", "[updates #9] x")] {
            assert!(
                matches!(
                    memory.note(author, text, at("2026-10-30T09:00")),
                    Err(MemoryError::Invalid { .. })
                ),
                "{author:?} / {text:?} is refused"
            );
        }
        let long = "x".repeat(275);
        assert!(
            matches!(
                memory.note("Arcee", &long, at("2026-10-30T09:00")),
                Err(MemoryError::Invalid { .. })
            ),
            "the prefix counts toward the limit"
        );
    }

    #[test]
    fn a_near_repeat_by_another_agent_is_flagged() {
        let scratch = Scratch::new();
        let memory = memory(
            &scratch,
            &[(
                "2026-10-28T09:00",
                "Arcee",
                "The dentist appointment is on Friday morning",
            )],
        );
        let outcome = memory
            .note(
                "Scout",
                "The dentist appointment is on Friday morning",
                at("2026-10-28T10:00"),
            )
            .expect("saved");
        assert!(
            outcome
                .warnings
                .first()
                .is_some_and(|warning| warning.contains("nearly repeats #0")),
            "authors do not hide a repeat: {:?}",
            outcome.warnings
        );
    }

    #[test]
    fn zoom_and_wake_show_blocks() {
        let scratch = Scratch::new();
        let memory = memory(
            &scratch,
            &[
                ("2026-10-28T09:00", "Arcee", "one"),
                ("2026-10-28T09:01", "Arcee", "two"),
            ],
        );
        let entries = memory.zoom(block("0-1")).expect("zoom");
        assert!(
            matches!(entries.as_slice(), [Entry::Note(a), Entry::Note(b)] if a.text == "one" && b.text == "two"),
            "a pair zooms to its notes: {entries:?}"
        );
        assert!(
            matches!(memory.zoom(block("4-5")), Err(MemoryError::Invalid { .. })),
            "past the end"
        );
        assert!(
            memory
                .wake()
                .expect("wake")
                .contains("#1 2026-10-28 [by Arcee] two"),
            "recent notes in full"
        );
    }

    #[test]
    fn a_summary_job_retries_across_calls_and_settles_once() {
        let scratch = Scratch::new();
        let memory = memory(
            &scratch,
            &[
                ("2026-10-28T09:00", "Arcee", "one"),
                ("2026-10-28T09:01", "Arcee", "two"),
            ],
        );
        let job = memory.compaction_job().expect("job").expect("one is due");
        assert_eq!(job.id.block, block("0-1"), "the pair");
        let Applied::Retry(retry) = memory
            .apply_compaction(&job.id, reply(&"y".repeat(300)))
            .expect("applied")
        else {
            panic!("a line too long is asked for again");
        };
        assert!(
            retry.prompt.contains("Your last line was 300 bytes"),
            "the retry says why"
        );
        let reopened = Memory::open(&scratch.path).expect("open");
        assert_eq!(
            reopened
                .compaction_job()
                .expect("job")
                .map(|again| again.id),
            Some(retry.id),
            "the try survives a new process"
        );
        assert!(
            matches!(
                reopened.apply_compaction(&job.id, reply("late")),
                Err(MemoryError::Conflict { .. })
            ),
            "an answer to the first try is stale"
        );
        assert_eq!(
            reopened
                .apply_compaction(&retry.id, reply("one and two"))
                .expect("applied"),
            Applied::Saved(crate::compactor::Written::ByModel),
            "saved"
        );
        assert_eq!(
            reopened
                .apply_compaction(&retry.id, reply("again"))
                .expect("applied"),
            Applied::Settled,
            "a retried apply does not write twice"
        );
        assert_eq!(reopened.compaction_job().expect("job"), None, "nothing due");
    }

    #[test]
    fn a_summary_job_over_changed_input_is_stale() {
        let scratch = Scratch::new();
        let memory = Memory::create(&scratch.path).expect("a new notebook");
        for n in 0..32 {
            memory
                .note("Arcee", &format!("note {n}"), at("2026-10-28T09:00"))
                .expect("saved");
        }
        // Blocks up to 16 notes are summarized from notes; 0-31 is built
        // from the summaries of its halves.
        let parent = loop {
            let job = memory.compaction_job().expect("job").expect("one is due");
            if job.id.block == block("0-31") {
                break job;
            }
            memory
                .apply_compaction(&job.id, reply(&format!("summary of {}", job.id.block)))
                .expect("saved");
        };
        memory.forget(block("16-31")).expect("forget");
        let half = memory.compaction_job().expect("job").expect("16-31 again");
        assert_eq!(
            half.id.block,
            block("16-31"),
            "the forgotten half comes first"
        );
        memory
            .apply_compaction(&half.id, reply("a different summary"))
            .expect("saved");
        let again = memory.compaction_job().expect("job").expect("0-31 again");
        assert_eq!(again.id.block, parent.id.block, "the same block is due");
        assert_ne!(again.id.digest, parent.id.digest, "with new input");
        assert!(
            matches!(
                memory.apply_compaction(&parent.id, reply("whole")),
                Err(MemoryError::Conflict { message }) if message.contains("input")
            ),
            "an answer about the old halves is refused"
        );
        assert_eq!(
            memory
                .apply_compaction(&again.id, reply("whole"))
                .expect("applied"),
            Applied::Saved(crate::compactor::Written::ByModel),
            "the current job saves"
        );
    }

    #[test]
    fn fired_times_are_kept_to_the_minute() {
        let scratch = Scratch::new();
        let memory = memory(&scratch, &[]);
        for raw in ["2026-10-31T08:00:15", "2026-10-31T08:00:45"] {
            let time: DateTime = raw.parse().expect("a time with seconds");
            memory
                .record_fired("tea", Some(time), time)
                .expect("recorded");
        }
        let ledger = crate::fired::read(&scratch.path).expect("ledger");
        assert_eq!(ledger.len(), 1, "seconds do not make a second entry");
    }

    #[test]
    fn a_dream_never_waits_for_another() {
        let scratch = Scratch::new();
        let memory = memory(&scratch, &NOTES);
        let now = at("2026-10-31T03:00");
        let job = memory
            .dream_job(Trigger::Nightly, None, now)
            .expect("job")
            .expect("five new notes");
        let held = std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(scratch.path.join(".dream.lock"))
            .expect("lock file");
        held.lock().expect("lock");
        assert!(
            matches!(
                memory.dream_job(Trigger::Nightly, None, now),
                Err(MemoryError::Busy { .. })
            ),
            "a held lock makes a new job busy, not a wait"
        );
        assert!(
            matches!(
                memory.apply_dream(&job.id, reply(&draft("eggs", "Omelette")), now),
                Err(MemoryError::Busy { .. })
            ),
            "a held lock makes an apply busy, not a conflict"
        );
        held.unlock().expect("unlock");
        assert!(
            memory
                .apply_dream(&job.id, reply(&draft("eggs", "Omelette")), now)
                .is_ok(),
            "the same apply goes through once the lock is free"
        );
    }

    #[test]
    fn an_oversized_mind_is_corrupt_and_the_next_dream_replaces_it() {
        let scratch = Scratch::new();
        let memory = memory(&scratch, &NOTES);
        let path = scratch.path.join(crate::mind::FILE);
        // One byte, then three-byte characters, so the read stops inside one.
        let text = format!("x{}", "あ".repeat(crate::mind::FILE_MAX / 3 + 1));
        assert!(
            !text.is_char_boundary(crate::mind::FILE_MAX + 1),
            "the read must stop inside a character to test the cut"
        );
        std::fs::write(&path, text).expect("written");
        assert!(
            matches!(memory.mind(), Err(MemoryError::Corrupt { .. })),
            "a MIND.md larger than Mnem writes is refused, whatever it holds"
        );
        let now = at("2026-10-31T03:00");
        let agenda = memory.agenda(now).expect("the agenda still reads");
        assert_eq!(agenda.problems.len(), 1, "and reports it: {agenda:?}");
        let job = memory
            .dream_job(Trigger::Nightly, None, now)
            .expect("a dream is not blocked by it")
            .expect("five new notes");
        memory
            .apply_dream(&job.id, reply(&draft("eggs", "Suggest an omelette")), now)
            .expect("applied");
        assert!(
            memory.mind().expect("read").is_some(),
            "the dream replaced the oversized file"
        );
    }

    #[test]
    fn recall_patterns_are_bounded() {
        let scratch = Scratch::new();
        let memory = memory(&scratch, &NOTES);
        assert!(
            memory.recall(r"\w{50}", 10).is_ok(),
            "an ordinary long pattern compiles"
        );
        assert!(
            matches!(
                memory.recall(r"(\w{50}){40}", 10),
                Err(MemoryError::Invalid { .. })
            ),
            "a pattern that compiles huge is refused"
        );
    }

    #[test]
    fn a_blank_note_is_refused() {
        let scratch = Scratch::new();
        let memory = memory(&scratch, &[]);
        for text in ["", "   ", "\u{1c}\u{1f}"] {
            assert!(
                matches!(
                    memory.note("Arcee", text, at("2026-10-31T09:00")),
                    Err(MemoryError::Invalid { .. })
                ),
                "the author prefix alone is not a note: {text:?}"
            );
        }
        assert_eq!(
            memory.recall(".", 10).expect("recall").len(),
            0,
            "nothing was written"
        );
    }

    #[test]
    fn a_refused_first_note_creates_no_notebook() {
        let scratch = Scratch::new();
        let dir = scratch.path.join("person").join("mnem");
        let long = "x".repeat(super::ENTRY_CHARS);
        for text in ["", long.as_str(), "[updates #0] nothing to update"] {
            assert!(
                matches!(
                    Memory::create_with_note(&dir, "Arcee", text, at("2026-10-31T09:00")),
                    Err(MemoryError::Invalid { .. })
                ),
                "refused: {text:?}"
            );
            assert!(!dir.exists(), "no directory left behind for {text:?}");
        }
        let (memory, outcome) =
            Memory::create_with_note(&dir, "Arcee", "Lives in Mumbai", at("2026-10-31T09:00"))
                .expect("created");
        assert_eq!(outcome.id, 0, "the first note");
        assert_eq!(memory.entry_chars(), super::ENTRY_CHARS, "default limit");
        let (_, again) =
            Memory::create_with_note(&dir, "Scout", "Likes tea", at("2026-10-31T09:05"))
                .expect("an existing notebook takes the note");
        assert_eq!(again.id, 1, "appended, not recreated");

        let seeded = scratch.path.join("seeded");
        std::fs::create_dir_all(&seeded).expect("dir");
        std::fs::write(seeded.join("config"), "ENTRY_CHARS=20\n").expect("config");
        assert!(
            matches!(
                Memory::create_with_note(&seeded, "Arcee", &"x".repeat(30), at("2026-10-31T09:00")),
                Err(MemoryError::Invalid { .. })
            ),
            "a seeded config's limit applies to the first note"
        );
        assert!(
            !crate::notebook::Notebook::exists(&seeded) && !seeded.join("TREE").exists(),
            "the refused note created no notebook in the seeded dir"
        );
    }

    #[test]
    fn a_read_only_open_creates_nothing_and_writes_nothing() {
        let scratch = Scratch::new();
        let missing = scratch.path.join("nobody");
        assert!(
            matches!(
                Memory::open_read_only(&missing),
                Err(MemoryError::Io { .. })
            ),
            "no notebook to open"
        );
        assert!(!missing.exists(), "opening created nothing");
        drop(memory(&scratch, &NOTES));
        std::fs::remove_dir_all(scratch.path.join("TREE")).expect("remove TREE");
        let reader = Memory::open_read_only(&scratch.path).expect("opened");
        assert_eq!(
            reader.recall("breakfast", 10).expect("recall").len(),
            2,
            "reads work"
        );
        assert!(reader.wake().is_ok(), "wake reads without TREE");
        assert!(reader.zoom(block("0-1")).is_ok(), "zoom reads without TREE");
        assert!(
            matches!(
                reader.note("Arcee", "x", at("2026-10-31T09:00")),
                Err(MemoryError::Invalid { .. })
            ),
            "writes are refused"
        );
        assert!(
            matches!(reader.compaction_job(), Err(MemoryError::Invalid { .. })),
            "summary jobs are refused"
        );
        assert!(
            !scratch.path.join("TREE").exists(),
            "reading did not recreate TREE"
        );
    }

    #[test]
    fn mind_without_nudges_keeps_its_revision_across_nudge_changes() {
        let scratch = Scratch::new();
        let memory = memory(&scratch, &NOTES);
        let now = at("2026-10-31T03:00");
        let job = memory
            .dream_job(Trigger::Nightly, None, now)
            .expect("job")
            .expect("five new notes");
        memory
            .apply_dream(&job.id, reply(&draft("eggs", "Suggest an omelette")), now)
            .expect("applied");
        let first = memory.mind().expect("read").expect("written");
        let shared = first.without_nudges();
        assert!(
            !shared.text.contains("## Nudges") && !shared.text.contains("omelette"),
            "no nudges: {}",
            shared.text
        );
        assert!(shared.text.contains("Lives in Delhi"), "the rest stays");
        let written =
            std::fs::read_to_string(scratch.path.join(crate::mind::FILE)).expect("MIND.md");
        let changed = written.replace("Suggest an omelette", "Suggest a frittata");
        std::fs::write(scratch.path.join(crate::mind::FILE), changed).expect("rewrite");
        let second = memory.mind().expect("read").expect("written");
        assert_ne!(first.revision, second.revision, "the whole file changed");
        assert_eq!(
            shared.revision,
            second.without_nudges().revision,
            "a nudge-only change keeps the shared revision"
        );
    }

    const NOTES: [(&str, &str, &str); 5] = [
        ("2026-10-28T09:00", "Arcee", "Lives in Mumbai"),
        (
            "2026-10-29T09:00",
            "Arcee",
            "Skipped breakfast, early meeting",
        ),
        ("2026-10-30T09:00", "Scout", "Skipped breakfast again"),
        ("2026-10-30T09:05", "Arcee", "[updates #0] Moved to Delhi"),
        ("2026-10-30T09:10", "Arcee", "Bought eggs and spinach"),
    ];

    fn draft(id: &str, action: &str) -> String {
        format!(
            "<mind>\n## Durable\n- Lives in Delhi (#3)\n## Active\n- Busy mornings (#1, #2)\n## Hunches\n## Nudges\n\
             - {id} | 2026-10-31T08:00 | 10:00 | {action} | Skipped breakfast; bought eggs (#2, #4) | notify\n</mind>\n"
        )
    }

    #[test]
    fn a_dream_job_applies_once_and_keeps_nudge_ids() {
        let scratch = Scratch::new();
        let memory = memory(&scratch, &NOTES);
        let now = at("2026-10-31T03:00");
        let job = memory
            .dream_job(Trigger::Nightly, Some("Name: Asha <not a tag>"), now)
            .expect("job")
            .expect("five new notes");
        assert!(
            job.prompt
                .contains("<user-profile>\nName: Asha ‹not a tag›\n</user-profile>"),
            "the profile goes in as data"
        );
        let report = memory
            .apply_dream(&job.id, reply(&draft("eggs", "Suggest an omelette")), now)
            .expect("applied");
        assert!(
            matches!(
                report.outcome,
                Outcome::Dreamed {
                    first: 0,
                    end: 5,
                    ..
                }
            ),
            "dreamed: {report:?}"
        );
        let mind = memory.mind().expect("read").expect("written");
        assert_eq!(
            memory
                .apply_dream(&job.id, reply(&draft("x", "y")), now)
                .expect("applied")
                .outcome,
            Outcome::Settled,
            "a retried apply does not write twice"
        );
        assert_eq!(
            memory.mind().expect("read").map(|again| again.revision),
            Some(mind.revision),
            "MIND.md is unchanged"
        );
        let timed = memory.agenda(now).expect("agenda").timed;
        assert_eq!(
            timed.first().map(|item| item.id.as_str()),
            Some("eggs"),
            "the nudge is scheduled"
        );
        memory
            .record_fired("eggs", Some(at("2026-10-31T08:00")), at("2026-10-31T08:00"))
            .expect("recorded");
        memory
            .record_fired("eggs", Some(at("2026-10-31T08:00")), at("2026-10-31T08:01"))
            .expect("recorded twice");
        assert_eq!(
            crate::fired::read(&scratch.path).expect("ledger").len(),
            1,
            "recording twice writes once"
        );
        memory
            .note(
                "Arcee",
                "Skipped breakfast once more today",
                at("2026-10-31T09:00"),
            )
            .expect("saved");
        let later = at("2026-10-31T09:30");
        let job = memory
            .dream_job(Trigger::Compact, None, later)
            .expect("job")
            .expect("one note is enough before compaction");
        let report = memory
            .apply_dream(
                &job.id,
                reply(&draft("omelette", "Suggest an omelette")),
                later,
            )
            .expect("applied");
        assert!(
            report
                .dropped
                .iter()
                .any(|dropped| dropped.line.starts_with("eggs |")),
            "renamed, it keeps its old id and is dropped as fired: {report:?}"
        );
        assert!(
            memory.agenda(later).expect("agenda").timed.is_empty(),
            "it does not fire twice"
        );
    }

    #[test]
    fn a_stale_dream_answer_is_refused() {
        let scratch = Scratch::new();
        let memory = memory(&scratch, &NOTES);
        let now = at("2026-10-31T03:00");
        let old = memory
            .dream_job(Trigger::Nightly, None, now)
            .expect("job")
            .expect("due");
        // Another dream reads only notes 0 and 1 first.
        let shorter = dream::DreamId {
            first: 0,
            end: 2,
            trigger: Trigger::Nightly,
        };
        let early = "<mind>\n## Durable\n- Lives in Mumbai (#0)\n## Active\n- Busy mornings (#1)\n## Hunches\n## Nudges\n</mind>\n";
        let report = memory
            .apply_dream(&shorter, reply(early), now)
            .expect("applied");
        assert!(
            matches!(report.outcome, Outcome::Dreamed { end: 2, .. }),
            "the shorter dream lands: {report:?}"
        );
        assert!(
            matches!(
                memory.apply_dream(&old.id, reply(&draft("eggs", "x")), now),
                Err(MemoryError::Conflict { .. })
            ),
            "an answer about notes 0 to 4 no longer fits a watermark at 2"
        );
        let next = memory
            .dream_job(Trigger::Nightly, None, now)
            .expect("job")
            .map(|job| job.id.first);
        assert_eq!(
            next, None,
            "three new notes are too few for a nightly dream"
        );
    }

    fn run<'a>(id: &'a str, due: &str, now: &str) -> NudgeInput<'a> {
        NudgeInput {
            id,
            due: at(due),
            now: at(now),
            note_tool: "memory_note",
        }
    }

    #[test]
    fn a_reminder_run_sends_its_note_once() {
        let scratch = Scratch::new();
        let memory = memory(
            &scratch,
            &[("2026-11-02T09:00", "main", "Call mum [at 2026-11-02T14:00]")],
        );
        let reminder = memory
            .nudge_run(&run("r0", "2026-11-02T14:00", "2026-11-02T14:00"))
            .expect("read")
            .expect("the reminder is due");
        assert!(reminder.notify, "a reminder is for the user");
        let message = reminder.message;
        assert!(
            message.starts_with(
                "A timed item is due at 2026-11-02T14:00. Handle it now; your reply is shown to the user."
            ) && message.contains(crate::heartbeat::CAUTION),
            "it opens with the due time and the caution: {message}"
        );
        assert!(
            message.contains("Reminder in your notes: #0 2026-11-02 [by main] Call mum")
                && message.contains("Id: r0."),
            "the reminder is described: {message}"
        );
        assert!(
            message.trim_end().ends_with("note it with memory_note."),
            "it closes with the harness's note tool: {message}"
        );
        let with_seconds = NudgeInput {
            due: "2026-11-02T14:00:30".parse().expect("a time with seconds"),
            ..run("r0", "2026-11-02T14:00", "2026-11-02T14:00")
        };
        assert!(
            memory.nudge_run(&with_seconds).expect("read").is_some(),
            "the due time counts to the minute"
        );
        assert!(
            memory
                .nudge_run(&run("r0", "2026-11-02T14:00", "2026-11-02T13:59"))
                .expect("read")
                .is_some(),
            "a run a little early still gets the message"
        );
        std::fs::write(scratch.path.join(crate::mind::FILE), "not a mind").expect("written");
        assert!(
            memory
                .nudge_run(&run("r0", "2026-11-02T14:00", "2026-11-02T14:00"))
                .expect("read")
                .is_some(),
            "a MIND.md that does not parse leaves the notes' reminders"
        );
        for (input, why) in [
            (
                run("r0", "2026-11-02T15:00", "2026-11-02T15:00"),
                "another due time",
            ),
            (
                run("r1", "2026-11-02T14:00", "2026-11-02T14:00"),
                "another id",
            ),
            (
                run("r0", "2026-11-02T14:00", "2026-11-10T14:00"),
                "a reminder past its grace days",
            ),
        ] {
            assert_eq!(
                memory.nudge_run(&input).expect("read"),
                None,
                "{why} is not live"
            );
        }
        memory
            .record_fired("r0", Some(at("2026-11-02T14:00")), at("2026-11-02T14:01"))
            .expect("recorded");
        let stamp = memory.agenda_stamp().expect("stamp");
        memory
            .record_fired("r0", Some(at("2026-11-02T14:00")), at("2026-11-02T14:03"))
            .expect("a retry is harmless");
        assert_eq!(
            memory.agenda_stamp().expect("stamp"),
            stamp,
            "a retried record changes nothing"
        );
        assert_eq!(
            memory
                .nudge_run(&run("r0", "2026-11-02T14:00", "2026-11-02T14:05"))
                .expect("read"),
            None,
            "a fired reminder does not run again"
        );
        assert!(
            matches!(
                memory.nudge_run(&run("r 0", "2026-11-02T14:00", "2026-11-02T14:00")),
                Err(MemoryError::Invalid { .. })
            ),
            "ids have no spaces"
        );
    }

    #[test]
    fn a_nudge_run_cites_its_notes_until_it_goes_stale() {
        let scratch = Scratch::new();
        let memory = memory(&scratch, &NOTES);
        let now = at("2026-10-31T03:00");
        let job = memory
            .dream_job(Trigger::Nightly, None, now)
            .expect("job")
            .expect("due");
        memory
            .apply_dream(&job.id, reply(&draft("eggs", "Suggest an omelette")), now)
            .expect("applied");
        let message = memory
            .nudge_run(&run("eggs", "2026-10-31T08:00", "2026-10-31T08:00"))
            .expect("read")
            .expect("the nudge is due")
            .message;
        assert!(
            message.contains("1. Suggest an omelette (tell the user)")
                && message.contains("#4 2026-10-30 [by Arcee] Bought eggs and spinach"),
            "the nudge and the notes it cites are shown: {message}"
        );
        assert_eq!(
            memory
                .nudge_run(&run("eggs", "2026-10-31T08:00", "2026-10-31T10:01"))
                .expect("read"),
            None,
            "past its until, the nudge is stale"
        );
    }

    #[test]
    fn a_corrected_reminder_runs_with_its_correction() {
        let scratch = Scratch::new();
        let memory = memory(
            &scratch,
            &[
                ("2026-11-02T09:00", "main", "Dentist [at 2026-11-03T10:00]"),
                ("2026-11-02T10:00", "main", "[updates #0] Dentist cancelled"),
            ],
        );
        let message = memory
            .nudge_run(&run("r0", "2026-11-03T10:00", "2026-11-03T10:00"))
            .expect("read")
            .expect("a correction without its own reminder leaves it")
            .message;
        assert!(
            message.contains(
                "A later note corrects this one; check it before you act:\n#1 2026-11-02 [by main] [updates #0] Dentist cancelled"
            ),
            "the correction is shown: {message}"
        );
        memory
            .record_fired("r0", Some(at("2026-11-03T10:00")), at("2026-11-03T10:00"))
            .expect("recorded");
        memory
            .note(
                "main",
                "[updates #1] Dentist back on [at 2026-11-03T10:00]",
                at("2026-11-03T10:05"),
            )
            .expect("saved");
        assert_eq!(
            memory
                .nudge_run(&run("r2", "2026-11-03T10:00", "2026-11-03T10:06"))
                .expect("read"),
            None,
            "the reminder it replaces already fired for that time"
        );
    }

    #[test]
    fn a_quiet_nudge_runs_without_the_user() {
        let scratch = Scratch::new();
        let memory = memory(&scratch, &NOTES);
        let now = at("2026-10-31T03:00");
        let job = memory
            .dream_job(Trigger::Nightly, None, now)
            .expect("job")
            .expect("due");
        let text = draft("eggs", "Plan an omelette").replace("| notify", "| quiet");
        memory
            .apply_dream(&job.id, reply(&text), now)
            .expect("applied");
        let timed = memory.agenda(now).expect("agenda").timed;
        assert_eq!(timed.len(), 1, "one timed quiet nudge on the agenda");
        assert!(
            timed
                .first()
                .is_some_and(|item| item.id == "eggs" && !item.notify),
            "agenda exposes notify=false for the quiet nudge: {timed:?}"
        );
        let stamp_before = memory.agenda_stamp().expect("stamp");
        let quiet = memory
            .nudge_run(&run("eggs", "2026-10-31T08:00", "2026-10-31T08:00"))
            .expect("read")
            .expect("the nudge is due");
        assert!(!quiet.notify, "the harness keeps the reply from the user");
        assert!(
            quiet
                .message
                .starts_with("A quiet item is due at 2026-10-31T08:00.")
                && quiet.message.contains(crate::heartbeat::CAUTION)
                && quiet
                    .message
                    .contains("1. Plan an omelette (prepare quietly; do not message the user)")
                && quiet
                    .message
                    .contains("#4 2026-10-30 [by Arcee] Bought eggs and spinach")
                && quiet
                    .message
                    .trim_end()
                    .ends_with("note it with memory_note.")
                && !quiet.message.contains("what the user says"),
            "the agent gets caution, quiet label, cited note, note_tool and no user-reply prompt: {}",
            quiet.message
        );
        memory
            .record_fired("eggs", Some(at("2026-10-31T08:00")), at("2026-10-31T08:01"))
            .expect("recorded");
        assert_ne!(
            memory.agenda_stamp().expect("stamp"),
            stamp_before,
            "recording the quiet nudge advances the agenda stamp"
        );
        assert_eq!(
            memory
                .nudge_run(&run("eggs", "2026-10-31T08:00", "2026-10-31T08:02"))
                .expect("read"),
            None,
            "once fired, the quiet nudge does not run again"
        );
        assert!(
            memory
                .agenda(at("2026-10-31T08:02"))
                .expect("agenda")
                .timed
                .is_empty(),
            "once fired, the quiet nudge leaves the agenda"
        );
    }

    #[test]
    fn next_session_run_separates_notify_and_quiet() {
        let scratch = Scratch::new();
        let mem = memory(&scratch, &NOTES);
        let now = at("2026-10-31T03:00");
        assert_eq!(
            mem.next_session_run(&SessionNudgeInput {
                now,
                notify: true,
                note_tool: "memory_note",
            })
            .expect("read"),
            None,
            "no MIND.md yet yields None"
        );
        let job = mem
            .dream_job(Trigger::Nightly, None, now)
            .expect("job")
            .expect("due");
        let text = "<mind>\n## Durable\n## Active\n## Hunches\n## Nudges\n\
            - ask | next session | - | Ask about the move | Moved to Delhi (#3) | notify\n\
            - prep | next session | - | Check omelette ingredients | Bought eggs (#4) | quiet\n\
            - timed | 2026-10-31T08:00 | - | Buy milk | Out of milk (#4) | notify\n\
            </mind>\n";
        mem.apply_dream(&job.id, reply(text), now).expect("applied");

        let read_only = Memory::open_read_only(&scratch.path).expect("open read-only");
        let notify_run = read_only
            .next_session_run(&SessionNudgeInput {
                now,
                notify: true,
                note_tool: "memory_note",
            })
            .expect("read")
            .expect("notify session nudge");
        assert!(notify_run.notify, "notify handoff is marked notify=true");
        assert_eq!(
            notify_run.ids,
            vec!["ask".to_owned()],
            "only notify next-session ids are returned"
        );
        assert!(
            notify_run
                .message
                .starts_with("For this session: 1 item from memory.")
                && !notify_run.message.contains("A timed item is due")
                && notify_run.message.contains(crate::heartbeat::CAUTION)
                && notify_run
                    .message
                    .contains("1. Ask about the move (tell the user)")
                && notify_run
                    .message
                    .contains("#3 2026-10-30 [by Arcee] [updates #0] Moved to Delhi")
                && notify_run.message.contains(
                    "or what the user says, is worth remembering, note it with memory_note."
                ),
            "notify handoff includes session wording, caution, cited note and note_tool: {}",
            notify_run.message
        );

        let quiet_run = read_only
            .next_session_run(&SessionNudgeInput {
                now,
                notify: false,
                note_tool: "memory_note",
            })
            .expect("read")
            .expect("quiet session nudge");
        assert!(!quiet_run.notify, "quiet handoff is marked notify=false");
        assert_eq!(
            quiet_run.ids,
            vec!["prep".to_owned()],
            "only quiet next-session ids are returned"
        );
        assert!(
            quiet_run
                .message
                .starts_with("Quiet prep for this session: 1 item from memory.")
                && !quiet_run.message.contains("A timed item is due")
                && quiet_run.message.contains(crate::heartbeat::CAUTION)
                && quiet_run.message.contains(
                    "1. Check omelette ingredients (prepare quietly; do not message the user)"
                )
                && quiet_run
                    .message
                    .contains("#4 2026-10-30 [by Arcee] Bought eggs and spinach")
                && !quiet_run.message.contains("what the user says")
                && quiet_run
                    .message
                    .trim_end()
                    .ends_with("note it with memory_note."),
            "quiet handoff includes quiet wording, caution, cited note and note_tool: {}",
            quiet_run.message
        );
    }

    #[test]
    fn next_session_run_is_idempotent_until_recorded_fired() {
        let scratch = Scratch::new();
        let mem = memory(&scratch, &NOTES);
        let now = at("2026-10-31T03:00");
        let job = mem
            .dream_job(Trigger::Nightly, None, now)
            .expect("job")
            .expect("due");
        let text = "<mind>\n## Durable\n## Active\n## Hunches\n## Nudges\n\
            - ask | next session | - | Ask about the move | Moved to Delhi (#3) | notify\n\
            - prep | next session | - | Check omelette ingredients | Bought eggs (#4) | quiet\n\
            </mind>\n";
        mem.apply_dream(&job.id, reply(text), now).expect("applied");

        let notify_input = SessionNudgeInput {
            now,
            notify: true,
            note_tool: "memory_note",
        };
        let quiet_input = SessionNudgeInput {
            now,
            notify: false,
            note_tool: "memory_note",
        };
        let first_notify = mem
            .next_session_run(&notify_input)
            .expect("read")
            .expect("notify item");
        assert_eq!(
            mem.next_session_run(&notify_input)
                .expect("read")
                .expect("still live before record_fired"),
            first_notify,
            "until record_fired is called, the same handoff is returned"
        );

        for id in &first_notify.ids {
            mem.record_fired(id, None, at("2026-10-31T09:00"))
                .expect("recorded");
        }
        assert_eq!(
            mem.next_session_run(&notify_input).expect("read"),
            None,
            "firing notify items clears only notify handoffs"
        );
        let quiet_run = mem
            .next_session_run(&quiet_input)
            .expect("read")
            .expect("quiet item remains live");
        for id in &quiet_run.ids {
            mem.record_fired(id, None, at("2026-10-31T09:01"))
                .expect("recorded");
        }
        assert_eq!(
            mem.next_session_run(&quiet_input).expect("read"),
            None,
            "once all items are recorded, next_session_run returns None"
        );
    }

    #[test]
    fn next_session_run_caps_at_brief_max_and_skips_stale_and_unreadable_mind() {
        let scratch = Scratch::new();
        let mem = memory(&scratch, &NOTES);
        let now = at("2026-10-31T12:00");
        let mut lines = vec![
            "# MIND\n\n## Durable\n## Active\n## Hunches\n## Nudges".to_owned(),
            "- expired | next session | 2026-10-31T10:00 | Old item | Stale (#0) | notify"
                .to_owned(),
        ];
        for i in 0..crate::heartbeat::BRIEF_MAX + 2 {
            lines.push(format!(
                "- s{i} | next session | - | Session item {i} | Context (#0) | notify"
            ));
        }
        std::fs::write(scratch.path.join(crate::mind::FILE), lines.join("\n")).expect("write");

        let input = SessionNudgeInput {
            now,
            notify: true,
            note_tool: "memory_note",
        };
        let first = mem
            .next_session_run(&input)
            .expect("read")
            .expect("first batch");
        assert_eq!(
            first.ids.len(),
            crate::heartbeat::BRIEF_MAX,
            "first handoff is capped at BRIEF_MAX"
        );
        assert!(
            !first.ids.contains(&"expired".to_owned()),
            "stale until item is excluded"
        );
        assert!(
            first.message.contains("2 more wait for a later session."),
            "cap notice counts waiting items: {}",
            first.message
        );
        assert!(
            first.message.starts_with(&format!(
                "For this session: {} items from memory.",
                crate::heartbeat::BRIEF_MAX
            )),
            "plural header for multiple items: {}",
            first.message
        );

        for id in &first.ids {
            mem.record_fired(id, None, now).expect("recorded");
        }
        let second = mem
            .next_session_run(&input)
            .expect("read")
            .expect("remaining batch");
        assert_eq!(
            second.ids,
            vec![
                format!("s{}", crate::heartbeat::BRIEF_MAX),
                format!("s{}", crate::heartbeat::BRIEF_MAX + 1),
            ],
            "remaining items follow after the first batch fires"
        );
        assert!(
            second
                .message
                .starts_with("For this session: 2 items from memory.")
                && !second.message.contains("more wait"),
            "second batch uses plural wording with no remaining wait line: {}",
            second.message
        );

        std::fs::write(scratch.path.join(crate::mind::FILE), "not a mind").expect("write");
        assert_eq!(
            mem.next_session_run(&input).expect("read"),
            None,
            "an unparseable MIND.md leaves next_session_run as None"
        );
    }

    #[test]
    fn the_agenda_stamp_changes_with_what_the_agenda_reads() {
        let scratch = Scratch::new();
        let memory = memory(&scratch, &NOTES);
        let first = memory.agenda_stamp().expect("stamp");
        assert_eq!(
            memory.agenda_stamp().expect("stamp"),
            first,
            "nothing changed, so neither does the stamp"
        );
        memory
            .note(
                "main",
                "Dentist [at 2026-11-04T10:00]",
                at("2026-11-02T09:00"),
            )
            .expect("saved");
        let noted = memory.agenda_stamp().expect("stamp");
        assert_ne!(noted, first, "a new note changes it");
        memory
            .record_fired("r5", Some(at("2026-11-04T10:00")), at("2026-11-04T10:00"))
            .expect("recorded");
        let fired = memory.agenda_stamp().expect("stamp");
        assert_ne!(fired, noted, "a fired item changes it");
        let now = at("2026-11-02T09:30");
        let job = memory
            .dream_job(Trigger::Nightly, None, now)
            .expect("job")
            .expect("six new notes");
        memory
            .apply_dream(&job.id, reply(&draft("eggs", "Suggest an omelette")), now)
            .expect("applied");
        assert_ne!(
            memory.agenda_stamp().expect("stamp"),
            fired,
            "a new MIND.md changes it"
        );
    }

    #[test]
    fn agenda_lists_sessions_and_events() {
        let scratch = Scratch::new();
        let memory = memory(&scratch, &NOTES);
        let now = at("2026-10-31T03:00");
        let job = memory
            .dream_job(Trigger::Nightly, None, now)
            .expect("job")
            .expect("due");
        let text = "<mind>\n## Durable\n## Active\n## Hunches\n## Nudges\n\
            - ask | next session | - | Ask about the move | Moved to Delhi (#3) | notify\n\
            - shop | event:arrived-home | - | Suggest an omelette | Bought eggs (#4) | notify\n</mind>\n";
        memory
            .apply_dream(&job.id, reply(text), now)
            .expect("applied");
        let agenda = memory.agenda(now).expect("agenda");
        assert_eq!(
            agenda.next_session.first().map(|item| &item.when),
            Some(&When::NextSession),
            "next session"
        );
        assert!(
            matches!(agenda.events.first().map(|item| &item.when), Some(When::Event(name)) if name == "arrived-home"),
            "waiting for an event"
        );
        assert!(
            matches!(
                memory.record_fired("two words", None, now),
                Err(MemoryError::Invalid { .. })
            ),
            "ids have no spaces"
        );
    }

    #[test]
    fn dream_nudge_suppresses_duplicate_note_reminder_at_same_minute() {
        let scratch = Scratch::new();
        let memory = memory(
            &scratch,
            &[
                ("2026-11-26T10:00", "main", "LKN match info"),
                (
                    "2026-11-26T10:05",
                    "main",
                    "Book LKN ticket [at 2026-11-27T20:00]",
                ),
            ],
        );
        let dream_at = at("2026-11-27T04:00");
        let job = memory
            .dream_job(Trigger::Compact, None, dream_at)
            .expect("job")
            .expect("due");
        let mind_reply = "<mind>\n## Durable\n## Active\n## Hunches\n## Nudges\n\
            - lkn-ticket | 2026-11-27T20:00 | - | Book LKN ticket | Tickets open at 20:00 (#0, #1) | notify\n</mind>\n";
        memory
            .apply_dream(&job.id, reply(mind_reply), dream_at)
            .expect("applied");
        let timed_ids: Vec<String> = memory
            .agenda(at("2026-11-27T19:00"))
            .expect("agenda")
            .timed
            .into_iter()
            .map(|item| item.id)
            .collect();
        assert_eq!(
            timed_ids,
            vec!["lkn-ticket".to_owned()],
            "Dream nudge citing #1 at the same minute suppresses r1"
        );
        assert_eq!(
            memory
                .nudge_run(&run("r1", "2026-11-27T20:00", "2026-11-27T20:00"))
                .expect("read"),
            None,
            "the covered note reminder does not run separately"
        );
        let due = at("2026-11-27T20:00");
        memory
            .record_fired("lkn-ticket", Some(due), at("2026-11-27T20:01"))
            .expect("recorded");
        let stamp = memory.agenda_stamp().expect("stamp");
        memory
            .record_fired("lkn-ticket", Some(due), at("2026-11-27T20:02"))
            .expect("retry succeeds");
        assert_eq!(
            memory.agenda_stamp().expect("stamp"),
            stamp,
            "retrying record_fired does not alter the ledger"
        );
        let ledger = crate::fired::read(&scratch.path).expect("ledger");
        assert!(
            crate::fired::has_fired(&ledger, "r1", Some(due)),
            "firing the covering Dream nudge also records r1"
        );
        memory
            .note("main", "Booked LKN tickets", at("2026-11-27T20:05"))
            .expect("saved");
        let later = at("2026-11-28T04:00");
        let next_job = memory
            .dream_job(Trigger::Compact, None, later)
            .expect("job")
            .expect("due");
        let cleared = "<mind>\n## Durable\n## Active\n- Booked LKN tickets (#2)\n## Hunches\n## Nudges\n</mind>\n";
        memory
            .apply_dream(&next_job.id, reply(cleared), later)
            .expect("applied");
        assert!(
            memory.agenda(later).expect("agenda").timed.is_empty(),
            "r1 does not resurrect once the Dream nudge is dropped"
        );
        assert_eq!(
            memory
                .nudge_run(&run("r1", "2026-11-27T20:00", "2026-11-28T04:00"))
                .expect("read"),
            None,
            "r1 stays fired after the Dream nudge is gone"
        );
    }

    #[test]
    fn duplicate_reminder_covers_correction_chain_stale_until_and_different_minute() {
        // Correction chain: #0 sets [at T], #1 updates #0 without [at],
        // Dream nudge at T citing #1 suppresses r0.
        let scratch = Scratch::new();
        let mem = memory(
            &scratch,
            &[
                ("2026-11-26T10:00", "main", "Dentist [at 2026-11-27T20:00]"),
                (
                    "2026-11-26T11:00",
                    "main",
                    "[updates #0] Bring insurance card",
                ),
            ],
        );
        let dream_at = at("2026-11-27T04:00");
        let job = mem
            .dream_job(Trigger::Compact, None, dream_at)
            .expect("job")
            .expect("due");
        let via_update = "<mind>\n## Durable\n## Active\n## Hunches\n## Nudges\n\
            - dentist-prep | 2026-11-27T20:00 | 20:30 | Dentist with card | Updated note (#1) | notify\n</mind>\n";
        mem.apply_dream(&job.id, reply(via_update), dream_at)
            .expect("applied");
        let timed_ids: Vec<String> = mem
            .agenda(at("2026-11-27T19:00"))
            .expect("agenda")
            .timed
            .into_iter()
            .map(|item| item.id)
            .collect();
        assert_eq!(
            timed_ids,
            vec!["dentist-prep".to_owned()],
            "citing a correction of #0 suppresses r0 at the same minute"
        );

        // Stale covering Dream nudge: until 20:30 passes unfired, so r0
        // becomes live again at 20:35.
        let after_until: Vec<String> = mem
            .agenda(at("2026-11-27T20:35"))
            .expect("agenda")
            .timed
            .into_iter()
            .map(|item| item.id)
            .collect();
        assert_eq!(
            after_until,
            vec!["r0".to_owned()],
            "once an unfired covering Dream nudge goes stale, r0 is live again"
        );

        // Different minute does NOT suppress: quiet prep at 18:00 citing #1
        // coexists with r0 at 20:00.
        let different_minute = "<mind>\n## Durable\n## Active\n## Hunches\n## Nudges\n\
            - dentist-prep | 2026-11-27T18:00 | - | Check clinic address | Updated note (#1) | quiet\n</mind>\n";
        std::fs::write(scratch.path.join(crate::mind::FILE), different_minute).expect("write");
        let both_ids: Vec<String> = mem
            .agenda(at("2026-11-27T17:00"))
            .expect("agenda")
            .timed
            .into_iter()
            .map(|item| item.id)
            .collect();
        assert_eq!(
            both_ids,
            vec!["dentist-prep".to_owned(), "r0".to_owned()],
            "a Dream nudge at a different minute does not suppress r0"
        );
    }

    #[test]
    fn duplicate_reminder_handles_legacy_ledger_and_fired_note_reminder() {
        let scratch = Scratch::new();
        let mem = memory(
            &scratch,
            &[
                ("2026-11-26T10:00", "main", "Dentist [at 2026-11-27T20:00]"),
                (
                    "2026-11-26T11:00",
                    "main",
                    "[updates #0] Bring insurance card",
                ),
            ],
        );
        // Legacy ledger: only the Dream nudge recorded in fired.log while it
        // is in MIND.md still treats r0 as fired.
        let legacy_mind = "<mind>\n## Durable\n## Active\n- Dentist appointment (#1)\n## Hunches\n## Nudges\n\
            - dentist-prep | 2026-11-27T20:00 | - | Dentist with card | Updated note (#1) | notify\n</mind>\n";
        std::fs::write(scratch.path.join(crate::mind::FILE), legacy_mind).expect("write");
        std::fs::write(
            scratch.path.join(crate::fired::FILE),
            "dentist-prep 2026-11-27T20:01 2026-11-27T20:00\n",
        )
        .expect("write legacy ledger");
        assert!(
            mem.agenda(at("2026-11-27T20:02"))
                .expect("agenda")
                .timed
                .is_empty(),
            "legacy fired entry on the Dream nudge also covers r0"
        );

        // Fired r0 prevents Dream nudge at the same minute both in
        // Agenda::read (direct MIND.md) and in apply_dream (mind::check).
        std::fs::write(
            scratch.path.join(crate::fired::FILE),
            "r0 2026-11-27T20:01 2026-11-27T20:00\n",
        )
        .expect("write r0 ledger");
        assert!(
            mem.agenda(at("2026-11-27T20:02"))
                .expect("agenda")
                .timed
                .is_empty(),
            "a fired r0 suppresses an unfired same-minute Dream nudge in MIND.md"
        );
        assert_eq!(
            mem.nudge_run(&run("dentist-prep", "2026-11-27T20:00", "2026-11-27T20:02"))
                .expect("read"),
            None,
            "and nudge_run refuses to run the covered Dream nudge"
        );
        mem.note("main", "After dentist", at("2026-11-27T21:00"))
            .expect("saved");
        let job = mem
            .dream_job(Trigger::Compact, None, at("2026-11-28T04:00"))
            .expect("job")
            .expect("due");
        let report = mem
            .apply_dream(&job.id, reply(legacy_mind), at("2026-11-28T04:00"))
            .expect("applied");
        assert!(
            report
                .dropped
                .iter()
                .any(|item| item.line.starts_with("dentist-prep |") && item.why.contains("r0")),
            "apply_dream drops a Dream nudge whose cited reminder r0 already fired: {report:?}"
        );
    }

    #[test]
    fn quiet_dream_nudge_does_not_suppress_note_reminder_at_same_minute() {
        let scratch = Scratch::new();
        let mem = memory(
            &scratch,
            &[(
                "2026-11-26T10:05",
                "main",
                "Book LKN ticket [at 2026-11-27T20:00]",
            )],
        );
        let dream_at = at("2026-11-27T04:00");
        let job = mem
            .dream_job(Trigger::Compact, None, dream_at)
            .expect("job")
            .expect("due");
        let quiet_mind = "<mind>\n## Durable\n## Active\n## Hunches\n## Nudges\n\
            - lkn-prep | 2026-11-27T20:00 | - | Check ticket portal | Ticket note (#0) | quiet\n</mind>\n";
        mem.apply_dream(&job.id, reply(quiet_mind), dream_at)
            .expect("applied");
        let timed_ids: Vec<String> = mem
            .agenda(at("2026-11-27T19:00"))
            .expect("agenda")
            .timed
            .into_iter()
            .map(|item| item.id)
            .collect();
        assert_eq!(
            timed_ids,
            vec!["lkn-prep".to_owned(), "r0".to_owned()],
            "a quiet Dream nudge never suppresses a user-facing note reminder"
        );
        mem.record_fired(
            "lkn-prep",
            Some(at("2026-11-27T20:00")),
            at("2026-11-27T20:01"),
        )
        .expect("recorded");
        let remaining_ids: Vec<String> = mem
            .agenda(at("2026-11-27T20:02"))
            .expect("agenda")
            .timed
            .into_iter()
            .map(|item| item.id)
            .collect();
        assert_eq!(
            remaining_ids,
            vec!["r0".to_owned()],
            "firing the quiet Dream nudge leaves r0 live"
        );
        assert!(
            mem.nudge_run(&run("r0", "2026-11-27T20:00", "2026-11-27T20:02"))
                .expect("read")
                .is_some_and(|item| item.notify),
            "r0 still runs as notify after the quiet nudge fired"
        );
    }

    #[test]
    fn covering_dream_nudge_shows_later_correction_inline() {
        let scratch = Scratch::new();
        let mem = memory(
            &scratch,
            &[("2026-11-26T10:00", "main", "Dentist [at 2026-11-27T20:00]")],
        );
        let dream_at = at("2026-11-27T04:00");
        let job = mem
            .dream_job(Trigger::Compact, None, dream_at)
            .expect("job")
            .expect("due");
        let mind_reply = "<mind>\n## Durable\n## Active\n## Hunches\n## Nudges\n\
            - dentist | 2026-11-27T20:00 | - | Remind about dentist | Appointment (#0) | notify\n</mind>\n";
        mem.apply_dream(&job.id, reply(mind_reply), dream_at)
            .expect("applied");
        mem.note(
            "main",
            "[updates #0] Dentist cancelled",
            at("2026-11-27T12:00"),
        )
        .expect("saved");
        let message = mem
            .nudge_run(&run("dentist", "2026-11-27T20:00", "2026-11-27T20:00"))
            .expect("read")
            .expect("dentist nudge is live")
            .message;
        assert!(
            message.contains(
                "A later note corrects this one; check it before you act:\n#1 2026-11-27 [by main] [updates #0] Dentist cancelled"
            ),
            "a covering Dream nudge surfaces later corrections to its cited note: {message}"
        );
    }

    const TOOLS: PassTools<'static> = PassTools {
        note: "memory_note",
        recall: "memory_recall",
    };

    fn scheduled(id: &str, due: Option<&str>) -> Scheduled {
        Scheduled {
            id: id.to_owned(),
            name: format!("run {id}"),
            due: due.map(at),
            status: "armed".to_owned(),
        }
    }

    fn input<'a>(since_note: u64, armed: &'a [Scheduled], ended: &'a [Scheduled]) -> PassInput<'a> {
        let now = at("2026-11-02T12:00");
        PassInput {
            since: None,
            since_note,
            armed,
            ended,
            day: pass::day(now),
            now,
            tools: TOOLS,
        }
    }

    /// A notebook of `count` notes, "Fact number 0" onwards.
    fn facts(scratch: &Scratch, count: usize) -> Memory {
        let texts: Vec<String> = (0..count).map(|n| format!("Fact number {n}")).collect();
        let mut notes = Vec::new();
        for text in &texts {
            notes.push(("2026-11-02T09:00", "main", text.as_str()));
        }
        memory(scratch, &notes)
    }

    #[test]
    fn a_note_pass_lists_what_was_noted_since_its_range_began() {
        let scratch = Scratch::new();
        let memory = memory(
            &scratch,
            &[
                ("2026-11-02T09:00", "main", "Lives in Mumbai"),
                ("2026-11-02T10:00", "main", "Sister is Ana"),
                (
                    "2026-11-02T11:00",
                    "main",
                    "[updates #1] Sister is Anna <b>",
                ),
            ],
        );
        let armed = [
            scheduled("late", Some("2026-11-03T09:00")),
            scheduled("undated", None),
            scheduled("soon", Some("2026-11-02T13:00")),
        ];
        let message = memory
            .note_pass(&PassInput {
                since: Some(at("2026-11-02T09:30")),
                ..input(1, &armed, &[])
            })
            .expect("a pass message");
        assert!(
            message.starts_with("Memory pass."),
            "the instructions come first"
        );
        assert!(
            message.contains("Note with memory_note,") && message.contains("memory_recall finds"),
            "the harness's tool names are used: {message}"
        );
        assert!(
            message.contains("(since 2026-11-02T09:30)"),
            "the range is named: {message}"
        );
        assert!(
            !message.contains("Mumbai"),
            "notes before the range are left out"
        );
        assert!(
            message.contains("- #1 2026-11-02 [superseded by #2] [by main] Sister is Ana"),
            "a corrected note is marked: {message}"
        );
        assert!(
            message.contains("Sister is Anna ‹b›"),
            "note text is defanged: {message}"
        );
        let soon = message.find("soon").expect("soon is listed");
        let late = message.find("late").expect("late is listed");
        let undated = message.find("undated").expect("undated is listed");
        assert!(
            soon < late && late < undated,
            "armed automations come soonest first, undated last"
        );
        assert!(
            message.contains("Finished or deleted since 2026-11-02T11:00:\n(none)"),
            "an empty section says so: {message}"
        );
        assert!(
            message
                .trim_end()
                .ends_with("reply NONE or the ids of the notes you wrote."),
            "the pass's own instruction comes last: {message}"
        );
    }

    #[test]
    fn the_sweep_dates_the_day_that_is_ending() {
        let scratch = Scratch::new();
        let memory = facts(&scratch, 1);
        let ended = [scheduled("yesterday", Some("2026-11-02T20:00"))];
        let message = memory
            .note_pass(&PassInput {
                now: at("2026-11-03T11:00"),
                day: pass::day(at("2026-11-03T10:59")),
                ..input(0, &[], &ended)
            })
            .expect("a pass message");
        assert!(
            message.contains("Finished or deleted since 2026-11-02T11:00:\n- yesterday"),
            "the sweep at the day start lists the day that is ending: {message}"
        );
    }

    #[test]
    fn a_note_pass_refuses_a_day_it_cannot_count_against() {
        let scratch = Scratch::new();
        let memory = facts(&scratch, 1);
        for day in [at("2026-11-03T12:00"), at("2026-10-31T12:00")] {
            let refused = memory.note_pass(&PassInput {
                day: day.date(),
                ..input(0, &[], &[])
            });
            assert!(
                matches!(refused, Err(MemoryError::Invalid { .. })),
                "at 2026-11-02T12:00 only 11-02 or 11-01 can be the pass day, not {day}"
            );
        }
    }

    #[test]
    fn a_note_pass_stays_bounded() {
        let scratch = Scratch::new();
        let memory = facts(&scratch, pass::NOTED_MAX + 2);
        let mut ended = Vec::new();
        for minute in 0..pass::ENDED_MAX {
            ended.push(scheduled(
                &format!("ended{minute:02}"),
                Some(&format!("2026-11-02T11:{minute:02}")),
            ));
        }
        ended.push(scheduled("undated-end", None));
        let mut armed = vec![
            Scheduled {
                name: format!("line\nbreak{}", "x".repeat(pass::NAME_MAX)),
                ..scheduled("long", None)
            },
            Scheduled {
                id: "<id>".to_owned(),
                name: "<".repeat(pass::NAME_MAX),
                status: "armed\u{2028}- fake · row".to_owned(),
                ..scheduled("odd", Some("2026-11-02T13:00"))
            },
        ];
        for minute in 0..pass::ARMED_MAX {
            armed.push(scheduled(
                &format!("armed{minute:02}"),
                Some(&format!("2026-11-02T14:{minute:02}")),
            ));
        }
        let message = memory
            .note_pass(&input(0, &armed, &ended))
            .expect("a pass message");
        assert!(
            message.contains("Review the whole conversation."),
            "no start time means everything"
        );
        assert!(
            message
                .contains("(2 earlier notes since then are not shown; memory_recall finds them.)"),
            "the notes left out are counted: {message}"
        );
        assert!(
            !message.contains("Fact number 1\n"),
            "the oldest are left out"
        );
        assert!(message.contains("Fact number 2\n"), "the newest are kept");
        assert!(
            !message.contains("ended00") && message.contains("ended01"),
            "only the oldest ended one is left out: {message}"
        );
        assert!(
            message.contains("ended09") && message.contains("undated-end"),
            "the newest ended ones are kept, undated as newest: {message}"
        );
        assert!(
            message.contains("(1 earlier one not shown.)"),
            "the ended ones left out are counted: {message}"
        );
        assert!(
            message.contains("(2 later ones not shown.)") && !message.contains("long"),
            "the latest armed ones are left out and counted: {message}"
        );
        assert!(
            message.contains("- ‹id› · "),
            "every field is defanged: {message}"
        );
        assert!(
            message.contains(" · armed - fake - row\n"),
            "a field stays on one line and cannot forge columns: {message}"
        );
        let brackets = "‹".repeat(pass::NAME_MAX / "‹".len());
        assert!(
            message.contains(&format!(" · {brackets} · ")),
            "a field is cut to NAME_MAX bytes after defanging: {message}"
        );
        assert!(
            matches!(
                memory.note_pass(&input(memory.len().expect("len") + 1, &[], &[])),
                Err(MemoryError::Invalid { .. })
            ),
            "a range past the notebook's end is a mistake"
        );
        assert!(!memory.is_empty().expect("read"), "it holds notes");
    }

    #[test]
    fn a_note_pass_counts_what_it_leaves_out_exactly() {
        let scratch = Scratch::new();
        let memory = facts(&scratch, pass::NOTED_MAX + 1);
        let all = memory
            .note_pass(&input(1, &[], &[]))
            .expect("a pass message");
        assert!(
            !all.contains("not shown"),
            "exactly NOTED_MAX notes all fit: {all}"
        );
        let one = memory
            .note_pass(&input(0, &[], &[]))
            .expect("a pass message");
        assert!(
            one.contains("(1 earlier note since then is not shown;"),
            "one left out is counted in the singular: {one}"
        );
        let end = memory.len().expect("len");
        let none = memory
            .note_pass(&input(end, &[], &[]))
            .expect("a pass message");
        assert!(
            none.contains("oldest first.\n(none)\n</already-noted>"),
            "a range that starts at the end lists nothing: {none}"
        );
    }
}
