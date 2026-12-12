# Two arrays of different local size on one grid, along one dimension:
# g = grid(t, (8, 8)), P of size 8 and Vx of size 9, both with halowidths = 1.
# field(g, A) (src/grid.jl) infers overlaps = 2 * halowidths + size(A) - g.nlocal,
# so P gets overlap 2 and Vx overlap 3. Both own size - overlaps = 6 lines per rank,
# so rank B starts 6 lines after rank A for either array.
include("common.jl")

function main()
    nlocal, hw = 8, 1
    fig = new_figure(1200, 560)
    Label(fig[0, 1], "Staggered arrays on one grid: grid(t, (8, 8)), halowidths = 1"; fontsize = 22, font = :bold, color = C.ink)
    for (k, (name, len)) in enumerate((("P", 8), ("Vx", 9)))
        ol = 2hw + len - nlocal
        ax = blank_axis(fig[k, 1]; title = "$name: size $len, inferred overlaps = $ol, owns $len - $ol = $(len - ol) lines per rank",
            titlesize = 19, titlecolor = C.ink, titlealign = :left)
        panel!(ax, len, hw, ol, 0.0)
        xlims!(ax, -4.5, 20); ylims!(ax, -0.2, 3.9)
    end
    elems, labs = legend_patches((C.halo, "halo (overwritten on receive)"), (C.send, "interior strip sent to the neighbor"),
        (C.inner, "other interior cells"))
    Legend(fig[3, 1], elems, labs; orientation = :horizontal, framevisible = false, labelcolor = C.ink)
    save_fig("staggered", fig)
end

main()
