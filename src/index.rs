//! What the tags in the log say, gathered in one scan.
//!
//! Nothing here is stored: every command that needs the index rebuilds it
//! from `LOG.txt`, so it can never disagree with the notes. A correction
//! always comes after the note it corrects, so `wake` and `zoom` read only
//! from the first note they show onward; `recall` and `day` read the whole
//! log, about 16 MB for a busy year.

use std::collections::HashMap;

use crate::day::Day;
use crate::notebook::Notebook;
use crate::notebook::NotebookError;
use crate::record::Note;
use crate::tags;
use crate::tags::Reminder;

/// The tags of every note in a log.
#[derive(Clone, Debug, Default)]
pub struct TagIndex {
    /// Each corrected note, and the latest note that names it in
    /// `[updates #id]`. Only links to earlier notes count.
    corrected_by: HashMap<u64, u64>,
    /// Notes whose `[on …]` day differs from the day they were written.
    happened: Vec<(Day, u64)>,
    /// Every note's reminder, in log order.
    reminders: Vec<(u64, Reminder)>,
}

impl TagIndex {
    /// Reads the tags of notes `first` up to, not including, `end`.
    /// Corrections of notes from `first` on are all found, since they come
    /// later; stopping at `end` keeps the marks to a snapshot of the log.
    pub fn build(notebook: &Notebook, first: u64, end: u64) -> Result<Self, NotebookError> {
        let mut index = Self::default();
        for note in notebook.scan_from(first)? {
            let note = note?;
            if note.id >= end {
                break;
            }
            index.add(&note);
        }
        Ok(index)
    }

    /// Adds one note, which must come after every note added before it.
    pub fn add(&mut self, note: &Note) {
        let found = tags::parse_lenient(&note.text);
        for target in found.updates {
            if target < note.id {
                self.corrected_by.insert(target, note.id);
            }
        }
        if let Some(day) = found.happened
            && day.as_str() != note.day
        {
            self.happened.push((day, note.id));
        }
        if let Some(reminder) = found.reminder {
            self.reminders.push((note.id, reminder));
        }
    }

    /// The newest note that corrects `id`, following chains of corrections:
    /// if 902 corrects 600, which corrects 455, the answer for 455 is 902.
    pub fn superseded_by(&self, id: u64) -> Option<u64> {
        let mut newest = *self.corrected_by.get(&id)?;
        // Each link points to a later note, so the chain ends.
        while let Some(&next) = self.corrected_by.get(&newest) {
            newest = next;
        }
        Some(newest)
    }

    /// Every earlier note that `id` corrects, directly or through notes it
    /// corrects in turn.
    pub fn corrects(&self, id: u64) -> Vec<u64> {
        let mut found = Vec::new();
        let mut frontier = vec![id];
        while let Some(newer) = frontier.pop() {
            for (&old, &by) in &self.corrected_by {
                if by == newer && !found.contains(&old) {
                    found.push(old);
                    frontier.push(old);
                }
            }
        }
        found
    }

    /// Every note in `id`'s correction chain: `id` itself, its newest
    /// superseding note (if any), and every earlier note that chain corrects.
    pub fn correction_chain(&self, id: u64) -> Vec<u64> {
        let top = self.superseded_by(id).unwrap_or(id);
        let mut chain = self.corrects(top);
        if !chain.contains(&top) {
            chain.push(top);
        }
        if !chain.contains(&id) {
            chain.push(id);
        }
        chain
    }

    /// Whether note `id` sets a reminder.
    pub fn has_reminder(&self, id: u64) -> bool {
        self.reminders.iter().any(|(note, _)| *note == id)
    }

    /// The notes that say they happened on `day`, though written on another.
    pub fn happened_on(&self, day: &Day) -> Vec<u64> {
        let mut ids = Vec::new();
        for (happened, id) in &self.happened {
            if happened == day {
                ids.push(*id);
            }
        }
        ids
    }

    /// Every reminder, with the note that set it, in log order.
    pub fn reminders(&self) -> &[(u64, Reminder)] {
        &self.reminders
    }

    /// The note as `wake`, `recall` and `zoom` show it: [`Note::line`], with
    /// `[superseded by #id]` before the text when a later note corrects it.
    pub fn shown(&self, note: &Note) -> String {
        match self.superseded_by(note.id) {
            Some(newer) => format!(
                "#{} {} [superseded by #{newer}] {}",
                note.id, note.day, note.text
            ),
            None => note.line(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TagIndex;
    use crate::day::Day;
    use crate::record::Note;

    fn note(id: u64, day: &str, text: &str) -> Note {
        Note {
            id,
            day: day.to_owned(),
            text: text.to_owned(),
        }
    }

    fn index(notes: &[Note]) -> TagIndex {
        let mut index = TagIndex::default();
        for note in notes {
            index.add(note);
        }
        index
    }

    #[test]
    fn corrections_chain_to_the_newest() {
        let index = index(&[
            note(0, "2026-10-01", "Lives in Mumbai"),
            note(1, "2026-10-02", "[updates #0] Lives in Pune"),
            note(2, "2026-10-03", "[updates #1] Lives in Delhi"),
            note(3, "2026-10-04", "[updates #9] a link forward is ignored"),
        ]);
        assert_eq!(index.superseded_by(0), Some(2), "follows the chain");
        assert_eq!(index.superseded_by(1), Some(2), "direct");
        assert_eq!(index.superseded_by(2), None, "the newest stands");
        assert_eq!(
            index.superseded_by(9),
            None,
            "only earlier notes can be corrected"
        );
        assert_eq!(
            index.shown(&note(0, "2026-10-01", "Lives in Mumbai")),
            "#0 2026-10-01 [superseded by #2] Lives in Mumbai",
            "the mark goes before the text"
        );
        assert_eq!(
            index.shown(&note(2, "2026-10-03", "[updates #1] Lives in Delhi")),
            "#2 2026-10-03 [updates #1] Lives in Delhi",
            "unmarked notes are shown as memo shows them"
        );
        let mut chain_from_0 = index.correction_chain(0);
        chain_from_0.sort_unstable();
        assert_eq!(
            chain_from_0,
            vec![0, 1, 2],
            "chain from oldest includes every note in the chain"
        );
        let mut chain_from_1 = index.correction_chain(1);
        chain_from_1.sort_unstable();
        assert_eq!(
            chain_from_1,
            vec![0, 1, 2],
            "chain from middle includes older and newer notes"
        );
        let mut chain_from_2 = index.correction_chain(2);
        chain_from_2.sort_unstable();
        assert_eq!(
            chain_from_2,
            vec![0, 1, 2],
            "chain from newest includes every earlier note"
        );
        assert_eq!(
            index.correction_chain(3),
            vec![3],
            "standalone note chain is only itself"
        );
    }

    #[test]
    fn happened_dates_and_reminders_are_listed() {
        let index = index(&[
            note(0, "2026-10-01", "Party [on 2026-09-28]"),
            note(1, "2026-10-01", "Lunch [on 2026-10-01]"),
            note(2, "2026-10-02", "Call mum [at 2026-10-03T18:00]"),
        ]);
        let day = Day::try_new("2026-09-28").expect("a date");
        assert_eq!(
            index.happened_on(&day),
            [0],
            "written later than it happened"
        );
        let same = Day::try_new("2026-10-01").expect("a date");
        assert!(
            index.happened_on(&same).is_empty(),
            "same-day tags add nothing"
        );
        assert_eq!(index.reminders().len(), 1, "one reminder");
        assert_eq!(
            index.reminders().first().map(|(id, _)| *id),
            Some(2),
            "set by #2"
        );
    }
}
