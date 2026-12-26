def norm_angle(a):
    return math.atan2(math.sin(a), math.cos(a))

def make_l_model(nx_s, ny_s, nx_h, ny_h):
    xs = np.linspace(0.004, 0.146, nx_s)
    ys = np.linspace(-0.021, 0.021, ny_s)
    gx, gy = np.meshgrid(xs, ys)
    shaft = np.column_stack((gx.ravel(), gy.ravel()))
    xh = np.linspace(0.154, 0.196, nx_h)
    yh = np.linspace(-0.021, 0.096, ny_h)
    hx, hy = np.meshgrid(xh, yh)
    head = np.column_stack((hx.ravel(), hy.ravel()))
    return np.vstack((shaft, head))

def voxel_downsample_2d(xy, cell):
    if len(xy) == 0:
        return xy
    min_x = float(np.min(xy[:, 0]))
    min_y = float(np.min(xy[:, 1]))
    ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
    stride = int(np.max(iy)) + 10
    keys = ix * stride + iy
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    sx = np.bincount(inv, weights=xy[:, 0]) / cnt
    sy = np.bincount(inv, weights=xy[:, 1]) / cnt
    return np.column_stack((sx, sy))

def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)

def score_l_pose(tx, ty, yaw, xy_ds, model_xy):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    cap = 0.04 * 0.04
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap)
    return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))

def fit_tool_pose(pts):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None
    med_xy = np.median(pts[:, :2], axis=0)
    r_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
    pts = pts[r_xy < 0.35]
    if len(pts) < 10:
        return None
    med_z = float(np.median(pts[:, 2]))
    pts = pts[np.abs(pts[:, 2] - med_z) < 0.05]
    if len(pts) < 10:
        return None
    z_top = float(np.percentile(pts[:, 2], 95))
    top_pts = pts[pts[:, 2] >= z_top - 0.015]
    if len(top_pts) >= 20:
        use_pts = top_pts
    else:
        use_pts = pts
    tool_z = float(np.median(use_pts[:, 2]) - 0.025)
    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.008)
    xy_fine = voxel_downsample_2d(xy, 0.005)
    model_coarse = make_l_model(15, 5, 5, 12)
    model_fine = make_l_model(21, 7, 7, 18)
    best_score = 1000000000.0
    best_tx = float(np.mean(xy[:, 0])) - 0.12045
    best_ty = float(np.mean(xy[:, 1])) - 0.01705
    best_yaw = 0.0
    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))
    for yaw in np.linspace(-1.31, 1.31, 51):
        yw = float(yaw)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 1))
        x_hi = float(np.percentile(rx, 99))
        y_lo = float(np.percentile(ry, 1))
        y_hi = float(np.percentile(ry, 99))
        loc_candidates = [(0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375), (c * cx_mean + s * cy_mean - 0.12045, -s * cx_mean + c * cy_mean - 0.01705)]
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse)
            if sc < best_score:
                best_score = sc
                best_tx = tx
                best_ty = ty
                best_yaw = yw
    step_xy = 0.008
    step_yaw = 0.05
    best_score = score_l_pose(best_tx, best_ty, best_yaw, xy_fine, model_fine)
    for round_idx in range(9):
        improved = True
        tries = 0
        while improved and tries < 4:
            improved = False
            tries += 1
            cur_tx = best_tx
            cur_ty = best_ty
            cur_yaw = best_yaw
            for dx in (-step_xy, 0.0, step_xy):
                for dy in (-step_xy, 0.0, step_xy):
                    for dyaw in (-step_yaw, 0.0, step_yaw):
                        if dx == 0.0 and dy == 0.0 and (dyaw == 0.0):
                            continue
                        sc = score_l_pose(cur_tx + dx, cur_ty + dy, cur_yaw + dyaw, xy_fine, model_fine)
                        if sc < best_score:
                            best_score = sc
                            best_tx = cur_tx + dx
                            best_ty = cur_ty + dy
                            best_yaw = cur_yaw + dyaw
                            improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    return (np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yaw))

def perceive(robot, ctx):
    cen_lx = 0.120454545
    cen_ly = 0.017045455

    def to_center(tx, ty, yw):
        c = math.cos(yw)
        s = math.sin(yw)
        return (tx + (c * cen_lx - s * cen_ly), ty + (s * cen_lx + c * cen_ly))

    def from_center(cx, cy, yw):
        c = math.cos(yw)
        s = math.sin(yw)
        return (cx - (c * cen_lx - s * cen_ly), cy - (s * cen_lx + c * cen_ly))

    def filter_isolated(xy, rad, min_nbr):
        if len(xy) < 25:
            return xy
        dx = xy[:, 0:1] - xy[:, 0:1].T
        dy = xy[:, 1:2] - xy[:, 1:2].T
        cnt = np.sum(dx * dx + dy * dy <= rad * rad, axis=1)
        kept = xy[cnt >= min_nbr + 1]
        if len(kept) >= max(15, int(0.6 * len(xy))):
            return kept
        return xy

    def score_cap(tx, ty, yw, xy_ds, model_xy, cap_sq):
        c = math.cos(yw)
        s = math.sin(yw)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap_sq)
        diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
        diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
        d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap_sq)
        return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))

    def loc_cands_for_yaw(yw, xy_pts, mean_x, mean_y):
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_pts[:, 0] + s * xy_pts[:, 1]
        ry = -s * xy_pts[:, 0] + c * xy_pts[:, 1]
        rx_min = float(np.min(rx))
        rx_max = float(np.max(rx))
        ry_min = float(np.min(ry))
        ry_max = float(np.max(ry))
        rx_p1 = float(np.percentile(rx, 1))
        rx_p99 = float(np.percentile(rx, 99))
        ry_p1 = float(np.percentile(ry, 1))
        ry_p99 = float(np.percentile(ry, 99))
        locs = [(0.5 * (rx_p1 + rx_p99) - 0.1, 0.5 * (ry_p1 + ry_p99) - 0.0375), (rx_max - 0.2, ry_min + 0.025), (rx_min, ry_min + 0.025), (rx_max - 0.2, ry_max - 0.1), (0.5 * (rx_min + rx_max) - 0.1, 0.5 * (ry_min + ry_max) - 0.0375), (c * mean_x + s * mean_y - cen_lx, -s * mean_x + c * mean_y - cen_ly)]
        out = []
        for lx0, ly0 in locs:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            out.append((tx, ty))
        return out

    def find_obb_yaws(xy_pts):
        best_area = 1000000000.0
        best_ang = 0.0
        xs = xy_pts[:, 0]
        ys = xy_pts[:, 1]
        for ang in np.linspace(0.0, 0.5 * math.pi, 90, endpoint=False):
            a = float(ang)
            c = math.cos(a)
            s = math.sin(a)
            rx = c * xs + s * ys
            ry = -s * xs + c * ys
            span_x = float(np.max(rx) - np.min(rx))
            span_y = float(np.max(ry) - np.min(ry))
            area = span_x * span_y
            if area < best_area:
                best_area = area
                best_ang = a
        return [norm_angle(best_ang + k * 0.5 * math.pi) for k in range(4)]

    def refine_pose(tx, ty, yw, xy_pts, model_pts, cap_sq, step_xy, step_yaw, n_rounds):
        cx, cy = to_center(tx, ty, yw)
        best_sc = score_cap(tx, ty, yw, xy_pts, model_pts, cap_sq)
        best_cx, best_cy, best_yw = (cx, cy, yw)
        s_xy = step_xy
        s_yw = step_yaw
        for r_idx in range(n_rounds):
            improved = True
            tries = 0
            while improved and tries < 5:
                improved = False
                tries += 1
                cur_cx, cur_cy, cur_yw = (best_cx, best_cy, best_yw)
                for dx in (-s_xy, 0.0, s_xy):
                    for dy in (-s_xy, 0.0, s_xy):
                        for dyw in (-s_yw, 0.0, s_yw):
                            if dx == 0.0 and dy == 0.0 and (dyw == 0.0):
                                continue
                            ncx = cur_cx + dx
                            ncy = cur_cy + dy
                            nyw = cur_yw + dyw
                            ntx, nty = from_center(ncx, ncy, nyw)
                            sc = score_cap(ntx, nty, nyw, xy_pts, model_pts, cap_sq)
                            if sc < best_sc:
                                best_sc = sc
                                best_cx = ncx
                                best_cy = ncy
                                best_yw = nyw
                                improved = True
            s_xy *= 0.5
            s_yw *= 0.5
        ftx, fty = from_center(best_cx, best_cy, best_yw)
        return (best_sc, ftx, fty, norm_angle(best_yw))

    def select_diverse(cand_list, max_keep):
        cand_list.sort(key=lambda item: item[0])
        selected = []
        for sc, tx, ty, yw in cand_list:
            too_close = False
            for ssc, stx, sty, syw in selected:
                if abs(norm_angle(yw - syw)) < 0.25 and math.hypot(tx - stx, ty - sty) < 0.03:
                    too_close = True
                    break
            if not too_close:
                selected.append((sc, tx, ty, yw))
            if len(selected) >= max_keep:
                break
        return selected

    def fit_l_tool(pts):
        finite = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite]
        if len(pts) < 10:
            return None
        med_xy = np.median(pts[:, :2], axis=0)
        d_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
        pts = pts[d_xy < 0.35]
        if len(pts) < 10:
            return None
        med_z = float(np.median(pts[:, 2]))
        pts = pts[np.abs(pts[:, 2] - med_z) < 0.08]
        if len(pts) < 10:
            return None
        z_vals = pts[:, 2]
        z_lo = float(np.percentile(z_vals, 2))
        z_hi = float(np.percentile(z_vals, 98))
        span_z = z_hi - z_lo
        if len(pts) >= 40 and span_z > 0.015:
            z_upper_cut = z_lo + 0.5 * span_z
            n_bins = max(4, int(math.ceil((z_hi - z_upper_cut) / 0.004)))
            hist, edges = np.histogram(z_vals, bins=n_bins, range=(z_upper_cut, z_hi + 0.0001))
            peak_idx = int(np.argmax(hist))
            peak_z = 0.5 * (float(edges[peak_idx]) + float(edges[peak_idx + 1]))
            near_peak = z_vals[np.abs(z_vals - peak_z) <= 0.008]
            if len(near_peak) >= 10:
                z_surface = float(np.median(near_peak))
            else:
                z_surface = float(np.percentile(z_vals, 90))
        else:
            z_surface = float(np.percentile(z_vals, 90))
        tool_z = z_surface - 0.025
        if tool_z < 0.005 or tool_z > 0.06:
            tool_z = 0.025
        top_pts = pts[np.abs(pts[:, 2] - z_surface) <= 0.016]
        if len(top_pts) >= 20:
            use_pts = top_pts
        else:
            upper_pts = pts[pts[:, 2] >= z_surface - 0.03]
            use_pts = upper_pts if len(upper_pts) >= 15 else pts
        xy_raw = use_pts[:, :2]
        xy_fine = filter_isolated(voxel_downsample_2d(xy_raw, 0.005), 0.015, 2)
        xy_coarse = filter_isolated(voxel_downsample_2d(xy_raw, 0.008), 0.02, 2)
        if len(xy_coarse) < 8:
            xy_coarse = xy_raw
        if len(xy_fine) < 8:
            xy_fine = xy_raw
        model_coarse = make_l_model(15, 5, 5, 12)
        model_fine = make_l_model(23, 7, 7, 19)
        mean_x = float(np.mean(xy_coarse[:, 0]))
        mean_y = float(np.mean(xy_coarse[:, 1]))
        obb_yaws = find_obb_yaws(xy_coarse)
        cap_coarse = 0.038 * 0.038
        cap_med = 0.028 * 0.028
        cap_fine = 0.016 * 0.016
        primary_yaws = [float(y) for y in np.linspace(-1.35, 1.35, 69)]
        for yw in obb_yaws:
            if abs(yw) <= 1.38:
                primary_yaws.append(yw)
        cands = []
        for yw in primary_yaws:
            for tx, ty in loc_cands_for_yaw(yw, xy_coarse, mean_x, mean_y):
                sc = score_cap(tx, ty, yw, xy_coarse, model_coarse, cap_coarse)
                cands.append((sc, tx, ty, yw))
        top_cands = select_diverse(cands, 5)
        best_sc = 1000000000.0
        best_tx = mean_x - cen_lx
        best_ty = mean_y - cen_ly
        best_yw = 0.0
        for sc0, tx0, ty0, yw0 in top_cands:
            sc1, tx1, ty1, yw1 = refine_pose(tx0, ty0, yw0, xy_coarse, model_coarse, cap_med, 0.009, 0.05, 3)
            sc2, tx2, ty2, yw2 = refine_pose(tx1, ty1, yw1, xy_fine, model_fine, cap_fine, 0.006, 0.03, 5)
            if sc2 < best_sc:
                best_sc, best_tx, best_ty, best_yw = (sc2, tx2, ty2, yw2)
        if best_sc > 0.00012:
            extra_yaws = [float(y) for y in np.linspace(-math.pi, -1.35, 28, endpoint=False)]
            extra_yaws += [float(y) for y in np.linspace(1.35, math.pi, 28, endpoint=False)]
            for yw in obb_yaws:
                if abs(yw) > 1.3:
                    extra_yaws.append(yw)
            extra_cands = []
            for yw in extra_yaws:
                yw_n = norm_angle(yw)
                for tx, ty in loc_cands_for_yaw(yw_n, xy_coarse, mean_x, mean_y):
                    sc = score_cap(tx, ty, yw_n, xy_coarse, model_coarse, cap_coarse)
                    extra_cands.append((sc, tx, ty, yw_n))
            for sc0, tx0, ty0, yw0 in select_diverse(extra_cands, 3):
                sc1, tx1, ty1, yw1 = refine_pose(tx0, ty0, yw0, xy_coarse, model_coarse, cap_med, 0.009, 0.05, 3)
                sc2, tx2, ty2, yw2 = refine_pose(tx1, ty1, yw1, xy_fine, model_fine, cap_fine, 0.006, 0.03, 5)
                if sc2 < best_sc:
                    best_sc, best_tx, best_ty, best_yw = (sc2, tx2, ty2, yw2)
        return (np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yw))
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])
    else:
        b_pts_raw = robot.color_points('blue')
        if b_pts_raw is not None:
            b_pts = np.asarray(b_pts_raw, dtype=float)
            if b_pts.ndim == 2 and b_pts.shape[1] >= 3 and (len(b_pts) > 0):
                b_pts = b_pts[np.all(np.isfinite(b_pts[:, :3]), axis=1), :3]
                if len(b_pts) > 0:
                    med_b = np.median(b_pts, axis=0)
                    keep_b = np.linalg.norm(b_pts - med_b, axis=1) < 0.08
                    if np.any(keep_b):
                        b_pts = b_pts[keep_b]
                    ctx['cube_xyz'] = np.array([float(np.median(b_pts[:, 0])), float(np.median(b_pts[:, 1])), 0.02], dtype=float)
                    ctx['cube_yaw'] = 0.0
    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and (len(pts) >= 10):
            fit = fit_l_tool(pts[:, :3])
            if fit is not None:
                tool_xyz, tool_yaw = fit
    if tool_xyz is None:
        red_res = robot.find_color('red')
        if red_res is not None:
            r_xyz = np.array(red_res[0], dtype=float)
            r_yaw = norm_angle(float(red_res[1]))
            c = math.cos(r_yaw)
            s = math.sin(r_yaw)
            ox = float(r_xyz[0]) - (c * cen_lx - s * cen_ly)
            oy = float(r_xyz[1]) - (s * cen_lx + c * cen_ly)
            tool_xyz = np.array([ox, oy, 0.025], dtype=float)
            tool_yaw = r_yaw
    ctx['tool_xyz'] = tool_xyz
    ctx['tool_yaw'] = float(tool_yaw) if tool_yaw is not None else 0.0
    ctx['base_xy'] = np.array([-0.615, 0.0], dtype=float)
    ctx['grasp_x_local'] = 0.04

def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    gx = float(tool_xyz[0]) + c * gx_local
    gy = float(tool_xyz[1]) + s * gx_local
    z_grasp = float(tool_xyz[2]) + 0.002
    z_hover = z_grasp + 0.12
    robot.open()
    grip_offset = 0.0
    grip_yaw = tool_yaw
    if not robot.move([gx, gy, z_hover], grip_yaw):
        grip_offset = math.pi
        grip_yaw = norm_angle(tool_yaw + math.pi)
        robot.move([gx, gy, z_hover], grip_yaw)
    if not robot.move([gx, gy, z_grasp], grip_yaw):
        robot.move([gx, gy, z_grasp + 0.005], grip_yaw)
    robot.close()
    robot.move([gx, gy, z_hover], grip_yaw)
    ctx['z_grasp'] = z_grasp
    ctx['grip_yaw_offset'] = grip_offset
    ctx['grasp_x_local'] = gx_local

def execute_hook(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))
    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    z_hook = z_grasp + 0.008
    hover_levels = [z_grasp + 0.1, z_grasp + 0.075]
    delta_candidates = [0.08, 0.0, 0.16, 0.24, -0.08, 0.35, -0.15]
    pocket_candidates = [(0.112, 0.0625), (0.116, 0.0625), (0.12, 0.0625), (0.124, 0.0625), (0.112, 0.058)]
    for lx_c, ly_c in pocket_candidates:
        rx_off = lx_c - gx_local
        ry_off = ly_c
        for delta in delta_candidates:
            phi = norm_angle(phi_radial + delta)
            yaw_cmd = norm_angle(phi + grip_offset)
            c = math.cos(phi)
            s = math.sin(phi)
            tcp_x = float(cube_xy[0]) - (c * rx_off - s * ry_off)
            tcp_y = float(cube_xy[1]) - (s * rx_off + c * ry_off)
            for z_hover in hover_levels:
                if robot.move([tcp_x, tcp_y, z_hover], yaw_cmd):
                    if robot.move([tcp_x, tcp_y, z_hook], yaw_cmd):
                        ctx['hook_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                        ctx['hook_phi'] = phi
                        ctx['hook_yaw_cmd'] = yaw_cmd
                        ctx['hook_z'] = z_hook
                        ctx['hook_lx_c'] = lx_c
                        return True
    return False

def hook(robot, ctx):
    execute_hook(robot, ctx)

def execute_pull(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    tcp_start = np.asarray(ctx['hook_tcp_xy'], dtype=float)
    phi = float(ctx['hook_phi'])
    yaw_cmd = float(ctx['hook_yaw_cmd'])
    z_hook = float(ctx['hook_z'])
    lx_c = float(ctx.get('hook_lx_c', 0.112))
    to_base = base_xy - cube_xy
    dist = float(np.linalg.norm(to_base))
    if dist < 1e-06:
        return
    u_radial = to_base / dist
    c = math.cos(phi)
    s = math.sin(phi)
    u_loc_y = -s * float(u_radial[0]) + c * float(u_radial[1])
    if u_loc_y >= 0.0:
        u_pull = u_radial
    else:
        u_pull = np.array([-c, -s], dtype=float)
    cos_rad = max(0.5, float(np.dot(u_pull, u_radial)))
    gap = max(0.0, 0.15 - lx_c - 0.02)
    r_target = 0.44
    pull_dist = max(0.0, (dist - r_target) / cos_rad + gap)
    pull_dist = min(pull_dist, 0.55)
    n_steps = max(1, int(math.ceil(pull_dist / 0.04)))
    last_xy = tcp_start.copy()
    for step_idx in range(1, n_steps + 1):
        frac = float(step_idx) / n_steps
        p_xy = tcp_start + u_pull * (pull_dist * frac)
        if float(np.linalg.norm(p_xy - base_xy)) < 0.28:
            break
        if robot.move([float(p_xy[0]), float(p_xy[1]), z_hook], yaw_cmd):
            last_xy = p_xy
        else:
            break
    robot.move([float(last_xy[0]), float(last_xy[1]), z_hook + 0.09], yaw_cmd)

def pull(robot, ctx):
    if 'hook_tcp_xy' not in ctx:
        return
    execute_pull(robot, ctx)
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    check = robot.find_color('blue')
    if check is not None:
        new_cube = np.array(check[0], dtype=float)
        if float(np.linalg.norm(new_cube[:2] - base_xy)) >= 0.56:
            ctx['cube_xyz'] = new_cube
            if execute_hook(robot, ctx):
                execute_pull(robot, ctx)