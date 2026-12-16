//! Write the `.pyi` stub of a built PyO3 extension from the introspection data
//! it carries (pyo3's `experimental-inspect`).
//!
//! Usage: `stubgen <module name> <extension .so> <output .pyi>`.

use std::path::PathBuf;
use std::{env, fs, process};

use pyo3_introspection::{introspect_cdylib, module_stub_files};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let [name, library, output] = args.as_slice() else {
        eprintln!("usage: stubgen <module name> <extension .so> <output .pyi>");
        process::exit(2);
    };
    let module = introspect_cdylib(PathBuf::from(library), name).unwrap_or_else(|error| {
        eprintln!("stubgen: cannot introspect {library}: {error}");
        process::exit(1);
    });
    let mut stubs = module_stub_files(&module);
    let Some(stub) = stubs.remove(&PathBuf::from("__init__.pyi")) else {
        eprintln!("stubgen: {library} has no stub for its root module");
        process::exit(1);
    };
    if !stubs.is_empty() {
        eprintln!("stubgen: {name} has submodules, which are not written");
        process::exit(1);
    }
    fs::write(output, stub).unwrap_or_else(|error| {
        eprintln!("stubgen: cannot write {output}: {error}");
        process::exit(1);
    });
}
