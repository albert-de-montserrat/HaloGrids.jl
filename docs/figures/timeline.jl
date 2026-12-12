# Schematic of the ways to order compute and halo exchange. Bar lengths are
# illustrative, not measured. Orders follow the docstrings of halo_exchange_start!
# and @hide_halo_communication in src/halo_exchange.jl, and examples/face_exchange.jl.
include("common.jl")

function bar!(ax, x0, x1, y, color, label; textcolor = C.ink)
    poly!(ax, Rect2f(x0, y, x1 - x0, 0.8); color, strokecolor = C.bg, strokewidth = 2)
    text!(ax, (x0 + x1) / 2, y + 0.4; text = label, align = (:center, :center), color = textcolor, fontsize = 15)
end

heading!(ax, base, label) =
    text!(ax, 0, base + 2.65; text = label, align = (:left, :bottom), color = C.ink, fontsize = 18, font = :bold)

# Dotted vertical marks for the start! and finish! calls of the group at `base`.
function marks!(ax, base, x_start, x_finish)
    for (x, label) in ((x_start, "start!"), (x_finish, "finish!"))
        lines!(ax, [Point2f(x, base - 0.1), Point2f(x, base + 2.0)]; color = C.mute, linestyle = :dot, linewidth = 1.5)
        text!(ax, x, base + 2.0; text = label, align = (:center, :bottom), color = C.ink, fontsize = 14)
    end
end

function main()
    blocking, full, faces, macro_ = 0.0, 3.6, 7.2, 10.8
    fig = new_figure(1200, 1040)
    Label(fig[0, 1], "Ordering compute and halo exchange"; fontsize = 22, font = :bold, color = C.ink)
    rows = ["MPI", "compute"]
    ax = Axis(fig[1, 1]; backgroundcolor = :transparent,
        yticks = ([b + dy for b in (blocking, full, faces, macro_) for dy in (0.4, 1.4)],
            [rows; rows; rows; "low-priority\nstream"; "high-priority\nstream"]),
        xlabel = "time (schematic, not to scale)", xticksvisible = false, xticklabelsvisible = false,
        yticksvisible = false, leftspinevisible = false, topspinevisible = false, rightspinevisible = false,
        bottomspinecolor = C.mute, xgridvisible = false, ygridvisible = false,
        yticklabelcolor = C.ink, xlabelcolor = C.ink)

    heading!(ax, blocking - 0.5, "blocking: update_halo!")
    bar!(ax, 0, 6, blocking + 1, C.inner, "kernel on the whole array")
    bar!(ax, 6, 9, blocking, C.halo, "update_halo!")

    heading!(ax, full, "split phase, region = :full")
    bar!(ax, 0, 1.5, full + 1, C.inner, "outer")
    bar!(ax, 1.5, 2.7, full, C.halo, "dims 1..N-1")
    bar!(ax, 2.7, 5.4, full + 1, C.inner, "inner box")
    bar!(ax, 2.7, 5.4, full, C.send, "last dim in flight")
    marks!(ax, full, 1.5, 5.4)

    heading!(ax, faces, "split phase, region = :faces")
    bar!(ax, 0, 3.6, faces + 1, C.inner, "inner box")
    bar!(ax, 0, 3.6, faces, C.send, "every requested dim in flight")
    bar!(ax, 3.6, 5.6, faces + 1, C.inner, "boundary slabs")
    marks!(ax, faces, 0, 3.6)

    heading!(ax, macro_ - 0.5, "@hide_halo_communication on a GPU backend")
    bar!(ax, 0, 1.5, macro_ + 1, C.inner, "outer slabs")
    bar!(ax, 1.5, 3.7, macro_ + 1, C.inner, "boundary updates")
    bar!(ax, 3.7, 6.9, macro_ + 1, C.halo, "update_halo! (every dim)")
    bar!(ax, 1.5, 6.9, macro_, C.inner, "inner box")

    limits!(ax, -0.2, 9.4, -0.3, macro_ + 3.0)
    Label(fig[2, 1], "Full split: start! completes every dimension except the last, so only the last one overlaps the inner work.\n" *
        "Face split: no dimension depends on another, so every requested dimension stays in flight.\n" *
        "Macro: the whole blocking exchange runs on one GPU stream while the inner box runs on another.";
        color = C.ink, fontsize = 15, justification = :center)
    save_fig("timeline", fig)
end

main()
