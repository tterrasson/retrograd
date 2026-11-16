mod args;
mod bench;
mod chat;
#[cfg(feature = "agent")]
mod collect;
mod decide;
mod distill_teacher;
mod inspect;
#[cfg(feature = "agent")]
mod judge;
mod preflight;
#[cfg(feature = "agent")]
mod scenarios;
#[cfg(feature = "serve")]
mod serve;
#[cfg(feature = "agent")]
mod tools;
mod train;

use std::env;

use retrograd::Error;

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .init();
    if let Err(err) = run() {
        eprintln!("error {err}");
        std::process::exit(1);
    }
}

fn run() -> retrograd::Result<()> {
    let mut args = env::args().skip(1);
    match args.next().as_deref() {
        Some("train") => {
            let rest: Vec<String> = args.collect();
            train::train(train::parse_train_args(&rest)?)
        }
        Some("bench") => bench::bench_model(args.collect()),
        Some("chat") => chat::chat_model(args.collect()),
        Some("inspect") => inspect::inspect_model(args.collect()),
        Some("decide") => decide::decide(args.collect()),
        Some("distill-teacher") => distill_teacher::distill_teacher(args.collect()),
        #[cfg(feature = "agent")]
        Some("judge") => judge::judge(args.collect()),
        #[cfg(feature = "agent")]
        Some("tools") => tools::tools(args.collect()),
        #[cfg(feature = "agent")]
        Some("scenarios") => scenarios::scenarios(args.collect()),
        #[cfg(feature = "agent")]
        Some("collect") => collect::collect(args.collect()),
        Some("preflight") => preflight::preflight_model(args.collect()),
        #[cfg(feature = "serve")]
        Some("serve") => serve::serve(args.collect()),
        Some("-h") | Some("--help") | None => {
            print_help();
            Ok(())
        }
        Some(command) => Err(Error::invalid(format!("unknown command '{command}'"))),
    }
}

fn print_help() {
    println!("{HELP}");
}

const HELP: &str = "retrograd

Commands:
  train <config.toml> [--resume [checkpoint.state]] [--model base.gguf]
        [--device auto|cpu|gpu]
  bench <config.toml> [--data eval.jsonl] [--model base.gguf]
        [--adapter adapter.gguf] [--device auto|cpu|gpu]
        [--format auto|text|jsonl] [--ctx N] [--limit N]
  bench --serving <config.toml> [--model base.gguf]
        [--device auto|cpu|gpu | --devices auto|cpu,gpu] [--ctx N]
        [--prompt-tokens N] [--decode-tokens N] [--ubatches 1,8,32,512]
        [--route-sample-every N] [--host-experts CACHE_MIB] [--expert-advise]
        [--seqs 1,4] [--repeats N] [--cache cold|hot|both] [--out report.md]
  chat <config.toml> [--compare] [--base-only] [--adapter adapter.gguf]
       [--model base.gguf] [--device auto|cpu|gpu] [--ctx N] [--system PROMPT]
       [--temp T] [--top-p P] [--max-new-tokens N] [--seed N]
  inspect --model base.gguf [--device auto|cpu|gpu]
  decide --model decision.gguf --request request.json|- [--adapter adapter.gguf]
         [--device auto|cpu|gpu] [--template systemone.jinja]
         [--max-head-tokens N] [--pack N]
  decide label --teacher MODEL.gguf|URL --data questions.jsonl --out labelled.jsonl
         [--teacher-model NAME] [--api-key-env ENV] [--adapter adapter.gguf]
         [--device auto|cpu|gpu] [--template-variables JSON]
  distill-teacher <config.toml> [--data corpus.jsonl] [--out corpus.topk]
        [--k N] [--model base.gguf] [--device auto|cpu|gpu] [--ctx N]
  judge eval <config.toml> --fixtures fixtures.jsonl
  tools list <config.toml> [--json] [--no-connect]
  scenarios generate <config.toml> [--force] [--dry-run]
  collect <config.toml> --out traces.jsonl [--k N] [--keep N] [--min-reward R]
          [--require-verified|--allow-unverified] [--raw] [--limit N] [--seed N]
          [--model base.gguf | --api] [--device auto|cpu|gpu]
          [--report report.json] [--force] [--pairs [--min-gap G]]
  preflight --model base.gguf [--device auto|cpu|gpu] [--targets a,b] [--strict]
  serve <config.toml> [--adapter adapter.gguf | --checkpoint dir/best.state | --base-only]
        [--model base.gguf] [--device auto|cpu|gpu] [--ctx N] [--slots N]
        [--host 127.0.0.1] [--port 8000] [--api-key KEY] [--model-name NAME]

Compatibility aliases:
  chat: --base_only --temperature --top_p --max_new_tokens --max-tokens";

#[cfg(test)]
mod help_tests {
    use super::*;

    #[test]
    fn help_names_every_accepted_subcommand_flag() {
        let groups: &[&[&str]] = &[
            train::FLAGS,
            bench::FLAGS,
            chat::FLAGS,
            inspect::FLAGS,
            decide::FLAGS,
            decide::label::FLAGS,
            distill_teacher::FLAGS,
            preflight::FLAGS,
            #[cfg(feature = "agent")]
            judge::FLAGS,
            #[cfg(feature = "agent")]
            tools::FLAGS,
            #[cfg(feature = "agent")]
            scenarios::FLAGS,
            #[cfg(feature = "agent")]
            collect::FLAGS,
            #[cfg(feature = "serve")]
            serve::FLAGS,
        ];
        for flag in groups.iter().flat_map(|flags| flags.iter()) {
            assert!(
                HELP.contains(flag),
                "accepted flag {flag} is absent from --help"
            );
        }
    }
}
