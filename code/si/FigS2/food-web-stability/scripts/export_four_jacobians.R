#!/usr/bin/env Rscript
# The default run rebuilds the Jacobians offline from data/inputs.
# For raw inputs, run Rscript scripts/export_four_jacobians.R AUTHOR_DIR [OUTPUT_DIR]
# Raw mode executes code from the source archive described in README.md.

food_web_J <- (function() {
  # Use UTF-8 temporarily for non-ASCII paths if Windows starts in the C locale.
  if (.Platform$OS.type == "windows" && Sys.getlocale("LC_CTYPE") == "C" &&
      isTRUE(l10n_info()$system.codepage == 65001)) {
    previous <- Sys.getlocale("LC_CTYPE")
    if (nzchar(Sys.setlocale("LC_CTYPE", ".UTF-8"))) {
      on.exit(Sys.setlocale("LC_CTYPE", previous), add = TRUE)
    }
  }
  invocation <- function() {
    for (frame in rev(sys.frames())) {
      path <- frame$ofile
      if (is.character(path) && length(path) == 1L && nzchar(path)) {
        if (!file.exists(path) && file.exists(basename(path))) path <- basename(path)
        return(list(path = path, args = character()))
      }
    }
    file_arg <- grep("^--file=", commandArgs(), value = TRUE)
    if (length(file_arg) && basename(file_arg[1L]) != "--file=-") {
      return(list(path = sub("^--file=", "", file_arg[1L]), args = commandArgs(TRUE)))
    }
    stop("Open the saved scripts/export_four_jacobians.R and click Source.", call. = FALSE)
  }

  # F[i, j] is the flux from resource i to consumer j.
  # With prey-level efficiency, J[i, j] = (e[j] * F[j, i] - F[i, j]) / M[j].
  jacobian <- function(input) {
    F <- input$F
    e <- input$efficiency
    M <- input$mass
    n <- length(input$labels)
    stopifnot(n > 0L, !anyNA(input$labels), !anyDuplicated(input$labels),
              identical(dim(F), c(n, n)), all(is.finite(F)), all(F >= 0),
              length(M) == n, all(is.finite(M)), all(M > 0),
              length(e) == n, all(is.finite(e)), all(e >= 0 & e <= 1),
              length(input$type) == n, all(input$type %in% c("plant", "animal", "detritus")))
    J <- matrix(0, n, n, dimnames = list(input$labels, input$labels))
    for (j in seq_len(n)) {
      J[, j] <- (e[j] * F[j, ] - F[, j]) / M[j]
      J[j, j] <- switch(input$type[j],
        plant = 0,
        animal = (e[j] - 1) * (F[j, j] / M[j]),
        detritus = sum(F[j, ]) / M[j]
      )
    }
    stopifnot(all(is.finite(J)))
    J
  }

  read_inputs <- function(directory, ids) {
    read_table <- function(name) {
      path <- file.path(directory, name)
      if (!file.exists(path)) {
        stop("Missing ", path, ". Extract the whole project, then click Source.", call. = FALSE)
      }
      utils::read.csv(path, stringsAsFactors = FALSE, fileEncoding = "UTF-8",
                      check.names = FALSE, strip.white = FALSE)
    }
    nodes <- read_table("nodes.csv")
    edges <- read_table("fluxes.csv")
    stopifnot(setequal(nodes$web, ids), setequal(edges$web, ids))
    lapply(ids, function(id) {
      v <- nodes[nodes$web == id, ]
      v <- v[order(v$id), ]
      f <- edges[edges$web == id, ]
      n <- nrow(v)
      stopifnot(identical(v$id, seq_len(n)), !anyDuplicated(f[c("resource", "consumer")]),
                all(f$resource %in% v$id), all(f$consumer %in% v$id))
      F <- matrix(0, n, n)
      F[cbind(f$resource, f$consumer)] <- f$flux
      list(labels = v$label, mass = v$biomass, efficiency = v$efficiency,
           type = v$metabolic_type, F = F)
    })
  }

  write_inputs <- function(inputs, directory) {
    if (!dir.exists(directory)) dir.create(directory, recursive = TRUE)
    nodes <- edges <- vector("list", length(inputs))
    for (i in seq_along(inputs)) {
      v <- inputs[[i]]
      id <- names(inputs)[i]
      nodes[[i]] <- data.frame(web = id, id = seq_along(v$labels), label = v$labels,
                               biomass = sprintf("%.17g", v$mass),
                               efficiency = sprintf("%.17g", v$efficiency),
                               metabolic_type = v$type, stringsAsFactors = FALSE)
      nz <- which(v$F != 0, arr.ind = TRUE)
      edges[[i]] <- data.frame(web = id, resource = nz[, 1L], consumer = nz[, 2L],
                               flux = sprintf("%.17g", v$F[nz]), stringsAsFactors = FALSE)
    }
    utils::write.csv(do.call(rbind, nodes), file.path(directory, "nodes.csv"),
                     row.names = FALSE, fileEncoding = "UTF-8")
    utils::write.csv(do.call(rbind, edges), file.path(directory, "fluxes.csv"),
                     row.names = FALSE, fileEncoding = "UTF-8")
  }

  cases <- list(
    list(name = "Afon Bidno", slug = "afon_bidno", meta = "meta.UK",
         script = "4. FuSED Streams_correction.R", summary = "meta.Streams.csv"),
    list(name = "Bridge brook lake", slug = "bridge_brook_lake", meta = "meta",
         script = "1. FuSED Lakes_correction.r", summary = "meta.Lakes.csv"),
    list(name = "SEW09", slug = "sew09", meta = "meta.BioExp",
         script = "3. FuSED Soils_correction.R", summary = "meta.Soils.csv"),
    list(name = "F1P3", slug = "f1p3", meta = "meta.RP",
         script = "2. FuSED Marine_correction.R", summary = "meta.Marine.csv")
  )

  read_authors <- function(case) {
    calc <- new.env(parent = globalenv())
    sys.source("Food_web_functions.r", envir = calc)
    lines <- readLines(case$script, warn = FALSE)
    find_line <- function(pattern, after = 0L) {
      idx <- grep(pattern, lines, perl = TRUE)
      idx <- idx[idx > after]
      if (!length(idx)) {
        stop(sprintf("Cannot locate '%s' in %s. Check the archive version.",
                     pattern, case$script), call. = FALSE)
      }
      idx[[1L]]
    }

    # Skip installation commands, unrelated sites and the authors' output writes.
    constants <- grep("^(perday|boltz|T0) *<-", lines)
    stopifnot(length(constants) == 3L)
    fn_start <- find_line("^Omnivory\\.species *= *function")
    fn_end <- find_line("^}$", fn_start)
    meta_start <- find_line(paste0("^\\Q", case$meta, "\\E *<- *read\\.csv"))
    meta_end <- find_line("^(web|lakes) *<- *unique\\(", meta_start)
    loop_start <- find_line("^for\\(i in 1:length\\((web|lakes)\\)\\) *\\{", meta_end)
    loop_end <- find_line("^ *## save stability value:", loop_start)
    setup <- lines[c(constants, fn_start:fn_end, meta_start:meta_end)]
    eval(parse(text = setup), envir = calc)
    lake <- case$slug == "bridge_brook_lake"
    calc$i <- match(case$name, if (lake) calc$lakes else calc$web)
    if (is.na(calc$i)) stop("Cannot find site in metadata: ", case$name)
    body <- lines[seq.int(loop_start + 1L, loop_end - 1L)]
    eval(parse(text = c("{", body, "}")), envir = calc)

    # The full Jacobian includes detritus and the lake volume conversion.
    J <- fluxweb::create.jacob(
      val.mat = calc$flux,
      biomasses = calc$attributes$biomass,
      efficiencies = calc$attributes$efficiencies,
      metabolic.types = calc$met.types,
      ef.level = "prey"
    )
    taxa <- if (lake) calc$attributes$taxonomy else calc$attributes$species
    if (case$slug == "f1p3") taxa <- make.names(taxa)
    stopifnot(!anyNA(taxa), !anyDuplicated(taxa), all(is.finite(J)),
              nrow(J) == length(taxa), ncol(J) == length(taxa))
    dimnames(J) <- list(taxa, taxa)

    published <- read.csv(case$summary, check.names = FALSE)
    ref <- published[which(published$FW_name == case$name), ]
    if (nrow(ref) != 1L) stop("Expected one published record for ", case$name)
    check <- function(value, expected, field) {
      if (!isTRUE(abs(value - expected) <= 1e-9 * max(1, abs(expected)))) {
        stop(sprintf("%s: %s mismatch (%.15g vs %.15g)",
                     case$name, field, value, expected), call. = FALSE)
      }
    }
    flux <- sum(calc$flux)
    max_real <- max(Re(eigen(J, only.values = TRUE)$values))
    check(flux, ref$flux, "published flux")
    check(calc$stab, ref$stability, "published stability")
    check(max_real, calc$stab, "max Re eig(J) vs stability.value")
    if (lake) {
      # Restore the lake CSV taxon order on both axes before comparing matrices.
      raw_file <- file.path("Lakes", paste0("Lakes_matrix_", case$name, ".csv"))
      original <- rownames(read.csv(raw_file, row.names = 1, check.names = FALSE))
      retained <- original[original %in% taxa]
      stopifnot(length(retained) == length(taxa))
      J <- J[retained, retained, drop = FALSE]
    }
    # Apply the same permutation to F, biomass and efficiencies as to the reference J.
    order_in_J <- match(rownames(J), taxa)
    input <- list(
      labels = rownames(J),
      mass = calc$attributes$biomass[order_in_J],
      efficiency = calc$attributes$efficiencies[order_in_J],
      type = as.character(calc$met.types[order_in_J]),
      F = unname(calc$flux[order_in_J, order_in_J, drop = FALSE])
    )
    stopifnot(isTRUE(all.equal(jacobian(input), J, tolerance = 1e-11)))
    input
  }

  from_archive <- function(directory) {
    if (!file.exists(file.path(directory, "Food_web_functions.r"))) {
      stop("Select the extracted author directory containing Food_web_functions.r.", call. = FALSE)
    }
    for (pkg in c("fluxweb", "igraph")) {
      if (!requireNamespace(pkg, quietly = TRUE)) {
        stop("Raw-source mode needs the R package ", pkg,
             ". See README.md or run without arguments for the offline calculation.", call. = FALSE)
      }
    }
    suppressPackageStartupMessages(library(fluxweb))
    suppressPackageStartupMessages(library(igraph))
    old <- setwd(directory)
    on.exit(setwd(old), add = TRUE)
    lapply(cases, read_authors)
  }

  run <- invocation()
  args <- run$args
  if (length(args) > 2L) stop("Expected zero arguments or AUTHOR_DIR [OUTPUT_DIR].")
  script <- normalizePath(run$path, winslash = "/", mustWork = TRUE)
  project <- dirname(dirname(script))
  ids <- vapply(cases, function(item) item$slug, character(1L))
  output <- if (length(args) == 2L) args[2L] else file.path(project, "rebuilt", "data")
  if (length(args)) {
    inputs <- from_archive(normalizePath(args[1L], mustWork = TRUE))
  } else {
    inputs <- read_inputs(file.path(project, "data", "inputs"), ids)
  }
  names(inputs) <- ids
  matrices <- lapply(inputs, jacobian)

  if (!dir.exists(output) && !dir.create(output, recursive = TRUE)) {
    stop("Could not create the output directory: ", output, call. = FALSE)
  }
  output <- normalizePath(output, winslash = "/", mustWork = TRUE)
  if (length(args)) write_inputs(inputs, file.path(output, "inputs"))
  for (id in names(matrices)) {
    path <- file.path(output, paste0("J_", id, ".csv"))
    J <- matrices[[id]]
    utils::write.csv(J, path, fileEncoding = "UTF-8")
    cat(sprintf("Saved %d x %d   %s\n", nrow(J), ncol(J), path))
  }
  matrices
})()
