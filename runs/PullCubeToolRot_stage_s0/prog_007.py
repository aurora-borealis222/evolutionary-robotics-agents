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

    def score_pose(tx, ty, yaw, xy_ds, model_xy, cap_sq, w_out, w_m2p):
        c = math.cos(yaw)
        s = math.sin(yaw)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap_sq)
        diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
        diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
        d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap_sq)
        return float(w_out * np.mean(d_out_sq) + w_m2p * np.mean(d_m2p_sq))

    def collect_candidates(yaw_list, xy_ds, model_ds, cap_sq):
        cx_mean = float(np.mean(xy_ds[:, 0]))
        cy_mean = float(np.mean(xy_ds[:, 1]))
        cx_med = float(np.median(xy_ds[:, 0]))
        cy_med = float(np.median(xy_ds[:, 1]))
        cands = []
        for yw in yaw_list:
            yw_f = norm_angle(float(yw))
            c = math.cos(yw_f)
            s = math.sin(yw_f)
            rx = c * xy_ds[:, 0] + s * xy_ds[:, 1]
            ry = -s * xy_ds[:, 0] + c * xy_ds[:, 1]
            x_lo = float(np.percentile(rx, 1))
            x_hi = float(np.percentile(rx, 99))
            y_lo = float(np.percentile(ry, 1))
            y_hi = float(np.percentile(ry, 99))
            anchors = [(0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375), (x_lo, y_lo + 0.025), (x_hi - 0.2, y_lo + 0.025), (x_hi - 0.2, y_hi - 0.1), (x_lo, y_hi - 0.1), (c * cx_mean + s * cy_mean - 0.12045, -s * cx_mean + c * cy_mean - 0.01705), (c * cx_med + s * cy_med - 0.12045, -s * cx_med + c * cy_med - 0.01705)]
            for lx0, ly0 in anchors:
                tx = c * lx0 - s * ly0
                ty = s * lx0 + c * ly0
                sc = score_pose(tx, ty, yw_f, xy_ds, model_ds, cap_sq, 1.5, 0.8)
                cands.append((sc, tx, ty, yw_f))
        return cands

    def pick_distinct(cands, max_n, ang_tol, pos_tol):
        cands.sort(key=lambda item: item[0])
        chosen = []
        for item in cands:
            is_dup = False
            for prev in chosen:
                if abs(norm_angle(item[3] - prev[3])) <= ang_tol and math.hypot(item[1] - prev[1], item[2] - prev[2]) <= pos_tol:
                    is_dup = True
                    break
            if not is_dup:
                chosen.append(item)
                if len(chosen) >= max_n:
                    break
        return chosen

    def refine_seed(tx, ty, yw, xy_ds, model_ds, step_xy, step_yaw, rounds, cap_schedule):
        cur_tx = tx
        cur_ty = ty
        cur_yaw = yw
        axial_moves = [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (1.0, 0.0, 1.0), (1.0, 0.0, -1.0), (-1.0, 0.0, 1.0), (-1.0, 0.0, -1.0), (0.0, 1.0, 1.0), (0.0, 1.0, -1.0), (0.0, -1.0, 1.0), (0.0, -1.0, -1.0), (1.0, 1.0, 0.0), (1.0, -1.0, 0.0), (-1.0, 1.0, 0.0), (-1.0, -1.0, 0.0)]
        for r_idx in range(rounds):
            cap_sq = cap_schedule[r_idx]
            best_sc = score_pose(cur_tx, cur_ty, cur_yaw, xy_ds, model_ds, cap_sq, 1.5, 0.8)
            improved = True
            tries = 0
            while improved and tries < 5:
                improved = False
                tries += 1
                base_tx = cur_tx
                base_ty = cur_ty
                base_yaw = cur_yaw
                for mx, my, myaw in axial_moves:
                    ntx = base_tx + mx * step_xy
                    nty = base_ty + my * step_xy
                    nyw = base_yaw + myaw * step_yaw
                    sc = score_pose(ntx, nty, nyw, xy_ds, model_ds, cap_sq, 1.5, 0.8)
                    if sc < best_sc:
                        best_sc = sc
                        cur_tx = ntx
                        cur_ty = nty
                        cur_yaw = nyw
                        improved = True
            step_xy *= 0.5
            step_yaw *= 0.5
        return (best_sc, cur_tx, cur_ty, norm_angle(cur_yaw))

    def fit_tool_robust(pts):
        finite = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite]
        if len(pts) < 10:
            return None
        for rad in (0.32, 0.26):
            med_xy = np.median(pts[:, :2], axis=0)
            r_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
            kept = pts[r_xy < rad]
            if len(kept) >= 10:
                pts = kept
        z_vals = pts[:, 2]
        z_lo = float(np.percentile(z_vals, 1))
        z_hi = float(np.percentile(z_vals, 99))
        if z_hi - z_lo > 0.07:
            n_bins = max(5, int(math.ceil((z_hi - z_lo) / 0.006)))
            hist, edges = np.histogram(z_vals, bins=n_bins, range=(z_lo, z_hi))
            peak_idx = int(np.argmax(hist))
            z_peak = 0.5 * (float(edges[peak_idx]) + float(edges[peak_idx + 1]))
            kept = pts[np.abs(z_vals - z_peak) < 0.055]
            if len(kept) >= 10:
                pts = kept
                z_vals = pts[:, 2]
        z_99 = float(np.percentile(z_vals, 99))
        z_min_top = max(float(np.percentile(z_vals, 1)), z_99 - 0.022)
        z_band = z_vals[(z_vals >= z_min_top) & (z_vals <= z_99 + 0.002)]
        z_top_face = float(np.percentile(z_vals, 95))
        if len(z_band) >= 15 and z_99 - z_min_top > 0.004:
            n_tbins = max(4, int(math.ceil((z_99 - z_min_top) / 0.002)))
            thist, tedges = np.histogram(z_band, bins=n_tbins, range=(z_min_top, z_99))
            tpeak = int(np.argmax(thist))
            avg_cnt = float(len(z_band)) / float(n_tbins)
            if float(thist[tpeak]) >= 1.8 * avg_cnt:
                z_mode = 0.5 * (float(tedges[tpeak]) + float(tedges[tpeak + 1]))
                face_mask = np.abs(z_vals - z_mode) <= 0.007
                if int(np.sum(face_mask)) >= 12:
                    z_top_face = float(np.median(z_vals[face_mask]))
                else:
                    z_top_face = z_mode
        tool_z = z_top_face - 0.025
        xy_all = pts[:, :2]
        xy_all_coarse = voxel_downsample_2d(xy_all, 0.008)
        top_pts = pts[np.abs(z_vals - z_top_face) <= 0.012]
        use_pts = pts
        if len(top_pts) >= 40:
            xy_top_coarse = voxel_downsample_2d(top_pts[:, :2], 0.008)
            span_top = np.percentile(top_pts[:, :2], 99, axis=0) - np.percentile(top_pts[:, :2], 1, axis=0)
            diag_top = math.hypot(float(span_top[0]), float(span_top[1]))
            if len(xy_top_coarse) >= 60 and diag_top >= 0.16 and (len(xy_top_coarse) >= 0.7 * len(xy_all_coarse)):
                use_pts = top_pts
        xy_use = use_pts[:, :2]
        xy_coarse = voxel_downsample_2d(xy_use, 0.008)
        xy_fine = voxel_downsample_2d(xy_use, 0.006)
        if len(xy_coarse) < 8:
            xy_coarse = xy_use
        if len(xy_fine) < 8:
            xy_fine = xy_use
        model_coarse = make_l_model(9, 3, 3, 8)
        model_fine = make_l_model(15, 5, 5, 13)
        obb_scores = []
        for ang in np.linspace(0.0, 0.5 * math.pi, 90, endpoint=False):
            af = float(ang)
            c = math.cos(af)
            s = math.sin(af)
            rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
            ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
            w = float(np.percentile(rx, 99.5) - np.percentile(rx, 0.5))
            h = float(np.percentile(ry, 99.5) - np.percentile(ry, 0.5))
            obb_scores.append((w * h, af))
        obb_scores.sort(key=lambda item: item[0])
        obb_bases = []
        for area, af in obb_scores:
            if all((abs(norm_angle(af - b)) > 0.1 for b in obb_bases)):
                obb_bases.append(af)
                if len(obb_bases) >= 2:
                    break
        yaw_list = [float(y) for y in np.linspace(-math.pi, math.pi, 72, endpoint=False)]
        for b in obb_bases:
            for k in range(4):
                yaw_list.append(norm_angle(b + k * 0.5 * math.pi))
        cap_coarse = 0.035 * 0.035
        cands = collect_candidates(yaw_list, xy_coarse, model_coarse, cap_coarse)
        coarse_seeds = pick_distinct(cands, 5, 0.18, 0.03)
        coarse_caps = [0.035 * 0.035, 0.025 * 0.025, 0.02 * 0.02, 0.015 * 0.015]
        mid_results = []
        for init_sc, tx, ty, yw in coarse_seeds:
            mid_results.append(refine_seed(tx, ty, yw, xy_coarse, model_coarse, 0.012, 0.06, 4, coarse_caps))
        fine_seeds = pick_distinct(mid_results, 3, 0.15, 0.025)
        fine_caps = [0.025 * 0.025, 0.02 * 0.02, 0.015 * 0.015, 0.015 * 0.015, 0.015 * 0.015]
        cap_final = 0.015 * 0.015
        final_best_sc = 1000000000.0
        final_tx = float(np.mean(xy_all[:, 0])) - 0.12045
        final_ty = float(np.mean(xy_all[:, 1])) - 0.01705
        final_yaw = 0.0
        for mid_sc, tx, ty, yw in fine_seeds:
            res_sc, rtx, rty, ryw = refine_seed(tx, ty, yw, xy_fine, model_fine, 0.004, 0.02, 5, fine_caps)
            eval_sc = score_pose(rtx, rty, ryw, xy_fine, model_fine, cap_final, 1.5, 0.8)
            if eval_sc < final_best_sc:
                final_best_sc = eval_sc
                final_tx = rtx
                final_ty = rty
                final_yaw = ryw
        return (np.array([final_tx, final_ty, tool_z], dtype=float), final_yaw)
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])
    else:
        raw_blue = robot.color_points('blue')
        if raw_blue is not None:
            bpts = np.asarray(raw_blue, dtype=float)
            if bpts.ndim == 2 and bpts.shape[1] >= 3 and (len(bpts) >= 5):
                bpts = bpts[np.all(np.isfinite(bpts[:, :3]), axis=1), :3]
                if len(bpts) >= 5:
                    bmed = np.median(bpts[:, :2], axis=0)
                    bkeep = np.linalg.norm(bpts[:, :2] - bmed, axis=1) < 0.08
                    if int(np.sum(bkeep)) >= 5:
                        bpts = bpts[bkeep]
                    bz_top = float(np.percentile(bpts[:, 2], 95))
                    ctx['cube_xyz'] = np.array([float(np.median(bpts[:, 0])), float(np.median(bpts[:, 1])), bz_top - 0.02], dtype=float)
                    ctx['cube_yaw'] = 0.0
    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and (len(pts) >= 10):
            fit = fit_tool_robust(pts[:, :3])
            if fit is not None:
                tool_xyz, tool_yaw = fit
    if tool_xyz is None:
        red_res = robot.find_color('red')
        if red_res is not None:
            r_xyz = np.array(red_res[0], dtype=float)
            r_yaw = norm_angle(float(red_res[1]))
            c = math.cos(r_yaw)
            s = math.sin(r_yaw)
            ox = float(r_xyz[0]) - (c * 0.12045 - s * 0.01705)
            oy = float(r_xyz[1]) - (s * 0.12045 + c * 0.01705)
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