# Shared palette and helpers for the documentation figures.
# Run any figure script with: julia --project=docs/figures docs/figures/<name>.jl
# or all of them with:        julia --project=docs/figures docs/figures/make_all.jl
using CairoMakie

const C = (
    bg = "#f7f8fa",     # figure background (opaque so SVGs read in light and dark themes)
    inner = "#d9dfe7",  # interior cells
    halo = "#eda65a",   # halo cells (overwritten on receive)
    send = "#64b5cd",   # cells packed and sent to a neighbor
    ink = "#143541",    # text and arrows
    mute = "#8b97a5",   # secondary lines and unavailable cells
    accent = "#c4553a", # emphasis
    grid = "#ffffff",   # cell borders
)

const ASSETS = joinpath(@__DIR__, "..", "src", "assets")

new_figure(w, h) = Figure(size = (w, h), backgroundcolor = C.bg, fontsize = 16, figure_padding = 24)

function blank_axis(pos; kw...)
    ax = Axis(pos; aspect = DataAspect(), backgroundcolor = :transparent, xautolimitmargin = (0.04, 0.04), yautolimitmargin = (0.04, 0.04), kw...)
    hidedecorations!(ax)
    hidespines!(ax)
    return ax
end

"""
    cells!(ax, x0, y0, colors)

Draw one unit square per entry of the color matrix `colors`. Entry `[i, j]` sits
at `(x0 + i - 1, y0 + j - 1)`.
"""
function cells!(ax, x0, y0, colors::AbstractMatrix)
    rects = [Rect2f(x0 + i - 1, y0 + j - 1, 1, 1) for i in axes(colors, 1), j in axes(colors, 2)]
    poly!(ax, vec(rects); color = Makie.to_color.(vec(colors)), strokecolor = C.grid, strokewidth = 1.5)
end

"""
    arrow!(ax, from, to; color, width)

Straight arrow from `from` to `to` (2-tuples).
"""
function arrow!(ax, from, to; color = C.ink, width = 2.5)
    p, q = Point2f(from...), Point2f(to...)
    d = q - p
    n = d / sqrt(sum(abs2, d))
    lines!(ax, [p, q - 0.17f0 * n]; color, linewidth = width)
    scatter!(ax, [q]; marker = :utriangle, rotation = atan(d[2], d[1]) - pi / 2, markersize = 14, color)
end

function save_fig(name, fig)
    mkpath(ASSETS)
    save(joinpath(ASSETS, name * ".svg"), fig)
    save(joinpath(ASSETS, name * ".png"), fig; px_per_unit = 2)
    println("wrote ", name)
end

legend_patches(pairs...) = (
    [PolyElement(color = c, strokecolor = C.grid) for (c, _) in pairs],
    [l for (_, l) in pairs],
)

# One-dimensional view of two neighboring ranks, shared by overlaps.jl and staggered.jl.
# `row!` colors `len` array lines by the rules of sendrange/recvrange in
# src/halo_exchange.jl: halo 1:hw and len-hw+1:len, sent strips ol-hw+1:ol and
# len-ol+1:len-ol+hw. `panel!` draws rank A above rank B, which starts len - ol lines later.
function row!(ax, x0, y, len, hw, ol; label)
    for i in 1:len
        col = i <= hw || i > len - hw ? C.halo : C.inner
        up_send = len - ol + 1 <= i <= len - ol + hw
        lo_send = ol - hw + 1 <= i <= ol
        (up_send || lo_send) && (col = C.send)
        cells!(ax, x0 + i - 1, y, fill(col, 1, 1))
    end
    text!(ax, x0 - 0.5, y + 0.5; text = label, align = (:right, :center), color = C.ink, fontsize = 18, font = :bold)
end

function panel!(ax, len, hw, ol, y)
    xB = len - ol
    row!(ax, 0, y + 1.6, len, hw, ol; label = "rank A")
    row!(ax, xB, y, len, hw, ol; label = "rank B")
    # shared physical lines
    lines!(ax, [Point2f(xB, y + 2.8), Point2f(xB, y - 0.2)]; color = C.mute, linewidth = 1.5, linestyle = :dot)
    lines!(ax, [Point2f(len, y + 2.8), Point2f(len, y - 0.2)]; color = C.mute, linewidth = 1.5, linestyle = :dot)
    bracket_y = y + 3.0
    lines!(ax, [Point2f(xB, bracket_y - 0.1), Point2f(xB, bracket_y), Point2f(len, bracket_y), Point2f(len, bracket_y - 0.1)];
        color = C.ink, linewidth = 2)
    text!(ax, (xB + len) / 2, bracket_y + 0.15; text = "$ol shared lines (overlap)", align = (:center, :bottom), color = C.ink, fontsize = 16)
    # A's upper send strip lands in B's lower halo
    arrow!(ax, (len - ol + hw / 2, y + 1.5), (xB + hw / 2, y + 1.1); color = C.ink)
end
