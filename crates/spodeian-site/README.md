# `spodeian-site`

The site kit. Each project writes one `pub const SITE: SiteManifest`; routes, navigation,
sitemap, meta tags and checks are generated from it.

**Stability: Experimental** until both client sites, the portal and one egui app use it.

The default features have no dependencies and build for native, `wasm32-unknown-unknown`,
Android and iOS.
