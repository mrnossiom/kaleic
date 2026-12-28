use std::path::PathBuf;

use clap::Parser;
use kaleic::{driver, session::SessionCtx};
use tracing_chrome::ChromeLayerBuilder;
use tracing_subscriber::{layer::SubscriberExt, registry::Registry, util::SubscriberInitExt};

mod options {
	use clap::ValueEnum;
	use kaleic::{codegen, session};

	#[derive(Debug, Clone, ValueEnum)]
	pub enum Backend {
		#[cfg(feature = "backend-cranelift")]
		Cranelift,
		#[cfg(feature = "backend-llvm")]
		Llvm,
	}

	impl From<&Backend> for codegen::Backend {
		fn from(val: &Backend) -> Self {
			match *val {
				#[cfg(feature = "backend-cranelift")]
				Backend::Cranelift => Self::Cranelift,
				#[cfg(feature = "backend-llvm")]
				Backend::Llvm => Self::Llvm,
			}
		}
	}

	#[derive(Debug, Clone, ValueEnum)]
	pub enum Linker {
		Ld,
		Lld,
		Wild,
	}

	impl From<&Linker> for codegen::Linker {
		fn from(val: &Linker) -> Self {
			match val {
				Linker::Ld => Self::Ld,
				Linker::Lld => Self::Lld,
				Linker::Wild => Self::Wild,
			}
		}
	}

	#[derive(Debug, Clone, ValueEnum)]
	pub enum PrintKind {
		Ast,
		AstPretty,
		Hir,
		HirPretty,
		BackendIr,
		Items,
		Env,
		Modules,
	}

	impl From<PrintKind> for session::PrintKind {
		fn from(val: PrintKind) -> Self {
			match val {
				PrintKind::Ast => Self::Ast,
				PrintKind::AstPretty => Self::AstPretty,
				PrintKind::Hir => Self::HigherIr,
				PrintKind::HirPretty => Self::HigherIrPretty,
				PrintKind::BackendIr => Self::BackendIr,
				PrintKind::Items => Self::NameEnv,
				PrintKind::Env => Self::TypeEnv,
				PrintKind::Modules => Self::Modules,
			}
		}
	}
}

// this has no default option, default options are in the options struct
#[derive(clap::Parser)]
struct Args {
	pub(crate) input: Option<PathBuf>,

	#[clap(long)]
	pub(crate) jit: bool,
	/// Whether to optimize the code
	#[clap(long)]
	pub(crate) opt: bool,

	#[clap(long)]
	pub(crate) trace: Option<PathBuf>,

	#[clap(long)]
	pub(crate) backend: Option<options::Backend>,
	#[clap(long)]
	pub(crate) linker: Option<options::Linker>,

	#[clap(long)]
	pub(crate) output: Option<PathBuf>,
	#[clap(long)]
	pub(crate) print: Vec<options::PrintKind>,
}

fn main() {
	let args = Args::parse();

	let (chrome_layer, _guard) = if let Some(trace) = &args.trace {
		let (chrome_layer, guard) = ChromeLayerBuilder::new()
			.include_args(true)
			.file(trace)
			.build();
		(Some(chrome_layer), Some(guard))
	} else {
		(None, None)
	};

	Registry::default().with(chrome_layer).init();

	let mut scx = SessionCtx::default();

	let SessionCtx { options, .. } = &mut scx;
	args.input
		.inspect(|value| options.input = Some(value.into()));
	args.backend.inspect(|value| options.backend = value.into());
	options.jit = args.jit;
	options.opt = args.opt;
	args.linker.inspect(|value| options.linker = value.into());
	args.output.inspect(|value| options.output = value.into());
	options.print.extend(args.print.into_iter().map(Into::into));

	driver::pipeline(&scx);
}
