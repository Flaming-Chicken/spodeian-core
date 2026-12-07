//! Runs the pipeline on the static fixture.

use std::fs;
use std::path::PathBuf;

use spodeian_site::build::pipeline::{Project, build};
use spodeian_site::manifest::{Brand, Env, PageDef, SiteManifest, page};

const PAGES: &[PageDef] = &[page(
    "home",
    "/",
    "Home",
    "Weekly pottery classes and weekend workshops for adults.",
)];
const SITE: SiteManifest = SiteManifest {
    id: "pottery",
    brand: Brand {
        name: "Pottery",
        ..Brand::EMPTY
    },
    base_url: "https://pottery.test",
    pages: PAGES,
    ..SiteManifest::DEFAULTS
};
const DRAFT: SiteManifest = SiteManifest {
    pages: &[page("new", "/new", "New", "Not ready.").draft()],
    ..SITE
};

/// A copy, so the build writes nothing into the source tree.
fn fixture() -> PathBuf {
    let from = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/static");
    let to = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("static");
    fs::create_dir_all(to.join("src")).unwrap();
    for file in ["Cargo.toml", "src/lib.rs"] {
        fs::copy(from.join(file), to.join(file)).unwrap();
    }
    to
}

#[test]
fn static_fixture_checks_builds_and_reports() {
    let root = fixture();
    let report_path = root.join("dist/report.json");
    let run = |site, content, env| {
        build(&Project {
            root: &root,
            site,
            content,
            env,
        })
    };

    let report = run(
        &SITE,
        &[("form.error", "Please provide your name")],
        Env::Production,
    )
    .unwrap();
    assert_eq!((report.env, report.api_mode), ("production", "off"));
    assert!(report.findings.iter().all(|f| f.warning));
    assert_eq!(report.findings.len(), 1);
    let json: serde_json::Value = serde_json::from_slice(&fs::read(&report_path).unwrap()).unwrap();
    assert_eq!(json["pages"][0], "/");
    assert_eq!(json["findings"][0]["warning"], true);
    assert!(root.join("dist/public").is_dir());

    let error = run(&SITE, &[("body", "Lorem ipsum")], Env::Preview).unwrap_err();
    assert_eq!(error.to_string(), "2 content check(s) failed");
    assert!(fs::read_to_string(&report_path).unwrap().contains("body"));

    assert!(run(&DRAFT, &[], Env::Production).is_err());

    // The production cfg reaches the compiler, as draft markers rely on it.
    let lib = concat!(
        "//! A draft marker.\n",
        "#![allow(unexpected_cfgs)]\n",
        "#[cfg(spodeian_production)]\n",
        "compile_error!(\"draft\");\n",
    );
    fs::write(root.join("src/lib.rs"), lib).unwrap();
    assert!(run(&SITE, &[], Env::Preview).is_ok());
    let error = run(&SITE, &[], Env::Production).unwrap_err();
    assert!(error.to_string().contains("clippy"), "{error}");
}
