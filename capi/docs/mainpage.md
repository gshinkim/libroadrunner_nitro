# roadrunner_nitro C API reference {#mainpage}

The C library of roadrunner_nitro: one DLL / shared library with two APIs.

- **libroadrunner's C API** (`rrc_api.h`, `rrc_types.h`, `rrc_utilities.h`): the same functions, types and
  conventions as libroadrunner's C wrapper, so programs written for libroadrunner work with roadrunner_nitro.
  These headers are verbatim copies of libroadrunner's (Apache License 2.0, (C) University of Washington), and
  their documentation is libroadrunner's. Stable.
- **Parameter estimation** (`rrc_fit.h`, functions prefixed `fit`): roadrunner_nitro's own API for fitting models
  to data (PEtab problems or problems built in C), with exact gradients, local and global optimizers, Fisher and
  profile-likelihood intervals, the bootstrap and prediction bands. See the [Modules](modules.html) page for its
  groups. **Provisional in 1.0**: it may still change in 1.x releases while it gains more use.

Conventions shared by both: opaque handles freed by their own functions; vectors, matrices, string arrays and text
returned by the library are owned by the caller and freed with `freeVector`, `freeMatrix`, `freeStringArray` and
`freeText`; matrices are row-major; errors are signalled by false, NULL or -1, with the message in `getLastError()`.

A complete example program: `capi/examples/fit.c` in the repository. The user manual (docs/manual) explains the
methods and shows the C API in use.

Build this reference: `doxygen capi/docs/Doxyfile` from the repository root; the HTML lands in
`target/doc-capi/html/index.html`.
