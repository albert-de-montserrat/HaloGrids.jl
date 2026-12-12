# Which cells are sent and received between two neighboring ranks along one dimension,
# for the default overlap (2 * halowidth) and a larger overlap.
# Geometry (row!/panel! in common.jl) follows sendrange/recvrange in src/halo_exchange.jl:
# with halowidth hw and overlap ol, the upper strip sent by the left rank is indices
# len-ol+1 : len-ol+hw, and the receiving halo of the right rank is 1:hw. Both name
# the same physical lines.
include("common.jl")

function main()
    fig = new_figure(1200, 560)
    Label(fig[0, 1], "Sent strips and halos along one dimension"; fontsize = 22, font = :bold, color = C.ink)
    ax1 = blank_axis(fig[1, 1]; title = "halowidths = 2, default overlaps = 4 (2 * halowidths)", titlesize = 19, titlecolor = C.ink, titlealign = :left)
    panel!(ax1, 12, 2, 4, 0.0)
    xlims!(ax1, -4.5, 20); ylims!(ax1, -0.2, 3.9)
    ax2 = blank_axis(fig[2, 1]; title = "halowidths = 2, overlaps = 6: the sent strip moves inward", titlesize = 19, titlecolor = C.ink, titlealign = :left)
    panel!(ax2, 12, 2, 6, 0.0)
    xlims!(ax2, -4.5, 20); ylims!(ax2, -0.2, 3.9)
    elems, labs = legend_patches((C.halo, "halo (overwritten on receive)"), (C.send, "interior strip sent to the neighbor"),
        (C.inner, "other interior cells"))
    Legend(fig[3, 1], elems, labs; orientation = :horizontal, framevisible = false, labelcolor = C.ink)
    save_fig("overlaps", fig)
end

main()
