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

    def norm_ang(a):
        return math.atan2(math.sin(a), math.cos(a))

    def make_model(nx_s, ny_s, nx_h, ny_h):
        xs = np.linspace(0.003, 0.148, nx_s)
        ys = np.linspace(-0.022, 0.022, ny_s)
        gx, gy = np.meshgrid(xs, ys)
        shaft = np.column_stack((gx.ravel(), gy.ravel()))
        xh = np.linspace(0.152, 0.197, nx_h)
        yh = np.linspace(-0.022, 0.097, ny_h)
        hx, hy = np.meshgrid(xh, yh)
        head = np.column_stack((hx.ravel(), hy.ravel()))
        return np.vstack((shaft, head))

    def voxel_ds(xy, cell, denoise):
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
        out = np.column_stack((sx, sy))
        if denoise and len(cnt) >= 30 and (float(np.median(cnt)) >= 4.0):
            keep = cnt >= 2
            if int(np.sum(keep)) >= max(20, int(0.75 * len(cnt))):
                out = out[keep]
        return out

    def dist_sq_l(px, py):
        d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
        d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
        d1sq = d1x * d1x + d1y * d1y
        d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
        d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
        d2sq = d2x * d2x + d2y * d2y
        return np.minimum(d1sq, d2sq)
    m_cx = float((0.0075 * 0.075 + 0.00625 * 0.175) / 0.01375)
    m_cy = float((0.0075 * 0.0 + 0.00625 * 0.0375) / 0.01375)

    def centroid_to_origin(cx, cy, yaw):
        c = math.cos(yaw)
        s = math.sin(yaw)
        return (cx - (c * m_cx - s * m_cy), cy - (s * m_cx + c * m_cy))

    def origin_to_centroid(tx, ty, yaw):
        c = math.cos(yaw)
        s = math.sin(yaw)
        return (tx + (c * m_cx - s * m_cy), ty + (s * m_cx + c * m_cy))

    def score_pose(cx, cy, yaw, xy_ds, model_xy, cap_out, cap_m2p):
        c = math.cos(yaw)
        s = math.sin(yaw)
        tx = cx - (c * m_cx - s * m_cy)
        ty = cy - (s * m_cx + c * m_cy)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        d_out_sq = np.minimum(dist_sq_l(lx, ly), cap_out)
        diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
        diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
        d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap_m2p)
        return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))

    def pca_angle(xy):
        if len(xy) < 5:
            return None
        cov = np.cov(xy.T)
        if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
            return None
        evals, evecs = np.linalg.eigh(cov)
        vec = evecs[:, 1]
        return math.atan2(float(vec[1]), float(vec[0]))

    def refine_pose(cx0, cy0, yaw0, xy_ds, model_xy, step_xy_start, step_yaw_start, rounds, cap_sq):
        best_cx = cx0
        best_cy = cy0
        best_yaw = yaw0
        best_sc = score_pose(best_cx, best_cy, best_yaw, xy_ds, model_xy, cap_sq, cap_sq)
        step_xy = step_xy_start
        step_yaw = step_yaw_start
        for r_idx in range(rounds):
            improved = True
            tries = 0
            while improved and tries < 4:
                improved = False
                tries += 1
                cur_cx = best_cx
                cur_cy = best_cy
                cur_yaw = best_yaw
                for dcx in (-step_xy, 0.0, step_xy):
                    for dcy in (-step_xy, 0.0, step_xy):
                        for dyaw in (-step_yaw, 0.0, step_yaw):
                            if dcx == 0.0 and dcy == 0.0 and (dyaw == 0.0):
                                continue
                            cand_yaw = cur_yaw + dyaw
                            if abs(cand_yaw) > 1.35:
                                continue
                            sc = score_pose(cur_cx + dcx, cur_cy + dcy, cand_yaw, xy_ds, model_xy, cap_sq, cap_sq)
                            if sc < best_sc:
                                best_sc = sc
                                best_cx = cur_cx + dcx
                                best_cy = cur_cy + dcy
                                best_yaw = cand_yaw
                                improved = True
            step_xy *= 0.5
            step_yaw *= 0.5
        return (best_sc, best_cx, best_cy, best_yaw)

    def fit_tool(pts):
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
        pts = pts[np.abs(pts[:, 2] - med_z) < 0.06]
        if len(pts) < 10:
            return None
        z_top = float(np.percentile(pts[:, 2], 95))
        top_pts = pts[(pts[:, 2] >= z_top - 0.015) & (pts[:, 2] <= z_top + 0.015)]
        tight_pts = pts[(pts[:, 2] >= z_top - 0.008) & (pts[:, 2] <= z_top + 0.008)]
        if len(top_pts) >= 20:
            use_pts = top_pts
        else:
            use_pts = pts
        if len(tight_pts) >= 15:
            tool_z = float(np.median(tight_pts[:, 2]) - 0.025)
        elif len(top_pts) >= 20:
            tool_z = float(np.median(top_pts[:, 2]) - 0.025)
        else:
            z_lo = float(np.percentile(pts[:, 2], 5))
            z_hi = float(np.percentile(pts[:, 2], 95))
            if z_hi - z_lo > 0.025:
                tool_z = 0.5 * (z_lo + z_hi)
            else:
                tool_z = float(np.median(pts[:, 2]) - 0.025)
        xy = use_pts[:, :2]
        xy_coarse = voxel_ds(xy, 0.009, True)
        xy_fine = voxel_ds(xy, 0.006, True)
        if len(xy_coarse) < 8 or len(xy_fine) < 8:
            return None
        model_coarse = make_model(14, 5, 5, 12)
        model_fine = make_model(22, 7, 7, 19)
        yaw_list = [float(y) for y in np.linspace(-1.25, 1.25, 63)]
        m_ang = pca_angle(model_coarse)
        o_ang = pca_angle(xy_coarse)
        if m_ang is not None and o_ang is not None:
            for offset in (0.0, math.pi):
                pyaw = norm_ang(o_ang - m_ang + offset)
                if abs(pyaw) <= 1.31:
                    yaw_list.append(pyaw)
        cx_mean = float(np.mean(xy_coarse[:, 0]))
        cy_mean = float(np.mean(xy_coarse[:, 1]))
        cap_coarse = 0.04 * 0.04
        scored = []
        for yw in yaw_list:
            c = math.cos(yw)
            s = math.sin(yw)
            rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
            ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
            x_lo = float(np.percentile(rx, 1))
            x_hi = float(np.percentile(rx, 99))
            y_lo = float(np.percentile(ry, 1))
            y_hi = float(np.percentile(ry, 99))
            loc_cands = [(0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375), (c * cx_mean + s * cy_mean - m_cx, -s * cx_mean + c * cy_mean - m_cy), (x_lo, y_lo + 0.025), (x_hi - 0.2, y_lo + 0.025), (x_hi - 0.2, y_hi - 0.1)]
            for lx0, ly0 in loc_cands:
                tx = c * lx0 - s * ly0
                ty = s * lx0 + c * ly0
                cx_c, cy_c = origin_to_centroid(tx, ty, yw)
                sc = score_pose(cx_c, cy_c, yw, xy_coarse, model_coarse, cap_coarse, cap_coarse)
                scored.append((sc, cx_c, cy_c, yw))
        scored.sort(key=lambda item: item[0])
        starts = []
        for item in scored:
            sc, cx_c, cy_c, yw = item
            distinct = True
            for prev in starts:
                if abs(norm_ang(yw - prev[3])) <= 0.12 and math.hypot(cx_c - prev[1], cy_c - prev[2]) <= 0.02:
                    distinct = False
                    break
            if distinct:
                starts.append(item)
                if len(starts) >= 5:
                    break
        stage_a = []
        for item in starts:
            res = refine_pose(item[1], item[2], item[3], xy_coarse, model_coarse, 0.01, 0.06, 2, 0.04 * 0.04)
            stage_a.append(res)
        stage_a.sort(key=lambda item: item[0])
        best_res = None
        for item in stage_a[:2]:
            res1 = refine_pose(item[1], item[2], item[3], xy_fine, model_fine, 0.006, 0.03, 3, 0.03 * 0.03)
            res2 = refine_pose(res1[1], res1[2], res1[3], xy_fine, model_fine, 0.002, 0.01, 4, 0.018 * 0.018)
            if best_res is None or res2[0] < best_res[0]:
                best_res = res2
        best_tx, best_ty = centroid_to_origin(best_res[1], best_res[2], best_res[3])
        return (np.array([best_tx, best_ty, tool_z], dtype=float), norm_ang(best_res[3]))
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
                    bpts = bpts[np.linalg.norm(bpts[:, :2] - bmed, axis=1) < 0.1]
                    if len(bpts) >= 5:
                        bz_top = float(np.percentile(bpts[:, 2], 95))
                        btop = bpts[bpts[:, 2] >= bz_top - 0.01]
                        if len(btop) >= 5:
                            bc_xy = np.median(btop[:, :2], axis=0)
                            bc_z = float(np.median(btop[:, 2]) - 0.02)
                        else:
                            bc_xy = np.median(bpts[:, :2], axis=0)
                            bc_z = float(np.median(bpts[:, 2]))
                        ctx['cube_xyz'] = np.array([float(bc_xy[0]), float(bc_xy[1]), bc_z], dtype=float)
                        ctx['cube_yaw'] = 0.0
    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and (len(pts) >= 10):
            fit = fit_tool(pts[:, :3])
            if fit is not None:
                tool_xyz, tool_yaw = fit
    if tool_xyz is None:
        red_res = robot.find_color('red')
        if red_res is not None:
            r_xyz = np.array(red_res[0], dtype=float)
            r_yaw = norm_ang(float(red_res[1]))
            while r_yaw > 0.5 * math.pi:
                r_yaw -= math.pi
            while r_yaw < -0.5 * math.pi:
                r_yaw += math.pi
            ox, oy = centroid_to_origin(float(r_xyz[0]), float(r_xyz[1]), r_yaw)
            tool_xyz = np.array([ox, oy, 0.025], dtype=float)
            tool_yaw = r_yaw
    if tool_xyz is not None:
        ctx['tool_xyz'] = tool_xyz
        ctx['tool_yaw'] = float(tool_yaw)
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