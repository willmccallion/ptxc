//! `ptxc chat`, its messages on the standard input.

use crate::ptxc;

#[test]
fn chat_reports_a_tokenizer_it_cannot_read_before_using_the_gpu() {
    let dir = tempfile::tempdir().unwrap();
    let tokenizer = dir.path().join("tokenizer.json");
    std::fs::write(&tokenizer, "{}").unwrap();

    let output = ptxc(&[
        "chat".as_ref(),
        "absent.onnx".as_ref(),
        "--tokenizer".as_ref(),
        tokenizer.as_os_str(),
    ]);

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("tokenizer.json") && stderr.contains("added_tokens"), "{stderr}");
}

#[cfg(feature = "gpu")]
mod gpu {
    use std::io::Write;
    use std::path::Path;
    use std::process::{Command, Stdio};

    /// What Qwen3 replies to `messages`, and what is shown beside it.
    fn said(messages: &str, options: &[&str]) -> (String, String) {
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let mut chat = Command::new(env!("CARGO_BIN_EXE_ptxc"))
            .arg("chat")
            .arg(data.join("models/qwen3-bf16/model.onnx"))
            .arg("--tokenizer")
            .arg(data.join("tokenizers/qwen3/tokenizer.json"))
            .args(options)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        chat.stdin.take().unwrap().write_all(messages.as_bytes()).unwrap();
        let output = chat.wait_with_output().unwrap();
        let shown = String::from_utf8(output.stderr).unwrap();
        assert!(output.status.success(), "{shown}");
        (String::from_utf8(output.stdout).unwrap(), shown)
    }

    #[test]
    #[ignore = "needs the bf16 Qwen3 export and its tokenizer"]
    fn qwen3_answers_and_remembers_what_it_was_told() {
        let messages = "My name is Ada. What is the capital of France?\n\nWhat is my name?\n";

        let (replies, shown) = said(messages, &["--no-think", "--top-k", "1"]);

        assert!(replies.contains("Paris") && replies.contains("Ada"), "{replies}\n{shown}");
        assert!(!replies.contains("think>"), "{replies}");
        assert_eq!(shown.matches("tokens/s").count(), 2, "{shown}");
    }

    #[test]
    #[ignore = "needs the bf16 Qwen3 export and its tokenizer"]
    fn qwen3_forgets_its_oldest_messages_when_the_context_has_no_room_for_them() {
        let story = "Remember this: the sky is blue and the grass is green. ".repeat(12);
        let messages = format!("My name is Ada. {story}\n{story}\nWhat is my name?\n");

        let (replies, shown) = said(&messages, &["--no-think", "--top-k", "1", "--context", "900"]);

        assert_eq!(shown.matches("tokens/s").count(), 3, "{shown}");
        assert!(!replies.lines().last().unwrap().contains("Ada"), "{replies}\n{shown}");
    }
}
