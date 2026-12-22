# Security policy

This repository is a fork of [Chemprop](https://github.com/chemprop/chemprop) with a self-hostable web
interface in [`web/`](web/).

## Reporting a vulnerability

Please **do not open a public issue** with the details of a security problem.

- **In the web interface** (`web/`): choose **Report a vulnerability** on this repository's
  [Security tab](https://github.com/tironiluca/chemprop/security). If that button is not offered, open an
  issue titled "Security contact" with **no details**, and a maintainer will give you a private channel.
- **In Chemprop itself** (the `chemprop` package and its command line): report it to the
  [Chemprop maintainers](https://github.com/chemprop/chemprop/security), who can fix it for everyone.

Please include what an attacker can do, what they need first, the steps against your own local setup, and
the commit you tested. Please give us a reasonable time to fix the problem before you disclose anything
publicly.

## Supported versions

There are no release branches. `main` is the only supported version, and fixes land there.
