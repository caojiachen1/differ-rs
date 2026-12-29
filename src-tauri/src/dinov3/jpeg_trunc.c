/* Truncated-scan progressive JPEG decode for the fast tier.
 *
 * libjpeg-turbo's turbojpeg wrapper cannot express "stop after N scans"
 * (TJPARAM_SCANLIMIT rejects the file instead). The native jpeglib API can:
 * buffered-image mode decodes incrementally and renders whatever scans are
 * complete, so after the first scan (DC only) or the first few scans we get
 * a low-frequency approximation of the image -- enough for a 256px embedding
 * input, at a fraction of the entropy-decode cost.
 *
 * Linked against the same jpeg-static.lib that turbojpeg-sys builds, so no
 * extra C dependency is added.
 */
#include <stdio.h>
#include "jpeglib.h"
#include <setjmp.h>
#include <stdlib.h>
#include <string.h>

struct differ_error_mgr {
    struct jpeg_error_mgr pub;
    jmp_buf setjmp_buffer;
};

static void differ_error_exit(j_common_ptr cinfo) {
    struct differ_error_mgr *e = (struct differ_error_mgr *)cinfo->err;
    longjmp(e->setjmp_buffer, 1);
}

int differ_jpeg_decode_truncated(
    const unsigned char *data, unsigned long len, int max_scan,
    int tw, int th,
    unsigned char **out, int *out_w, int *out_h)
{
    struct jpeg_decompress_struct cinfo;
    struct differ_error_mgr jerr;
    unsigned char *buf = NULL;

    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = differ_error_exit;
    if (setjmp(jerr.setjmp_buffer)) {
        /* corrupt stream / OOM: clean up and report failure */
        int st = (int)cinfo.global_state;
        fprintf(stderr, "[differ] ERREXIT msg=%d state=%d\n",
                (int)cinfo.err->msg_code, st);
        jpeg_destroy_decompress(&cinfo);
        free(buf);
        return -100 - st;
    }

    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, data, (unsigned long)len);
    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
        fprintf(stderr, "[differ] header fail msg=%d state=%d\n",
                (int)cinfo.err->msg_code, (int)cinfo.global_state);
        jpeg_destroy_decompress(&cinfo);
        return -1;
    }

    /* Largest 1/8..1/2 DCT scale whose dimensions cover tw x th, matching
     * the pipeline's turbojpeg fast path. */
    cinfo.scale_num = 1;
    cinfo.scale_denom = 8;
    jpeg_calc_output_dimensions(&cinfo);
    if (cinfo.output_width < (JDIMENSION)tw || cinfo.output_height < (JDIMENSION)th) {
        cinfo.scale_num = 1;
        cinfo.scale_denom = 4;
        jpeg_calc_output_dimensions(&cinfo);
        if (cinfo.output_width < (JDIMENSION)tw || cinfo.output_height < (JDIMENSION)th) {
            cinfo.scale_num = 1;
            cinfo.scale_denom = 2;
            jpeg_calc_output_dimensions(&cinfo);
        }
    }
    cinfo.out_color_space = JCS_RGB;
    cinfo.buffered_image = TRUE;
    jpeg_start_decompress(&cinfo);

    /* Buffered-image protocol: render pass N requires jpeg_start_output,
     * which consumes input until scan N is available. Passing max_scan
     * makes libjpeg itself decode only up to that scan. */
    jpeg_start_output(&cinfo, max_scan);
    if (!cinfo.input_scan_number || cinfo.input_scan_number < max_scan) {
        /* stream ended before max_scan scans (or single-scan file):
         * everything available has been consumed by start_output */
    }

    size_t stride = (size_t)cinfo.output_width * 3u;
    buf = (unsigned char *)malloc(stride * cinfo.output_height);
    if (!buf) {
        jpeg_destroy_decompress(&cinfo);
        return -2;
    }
    while (cinfo.output_scanline < cinfo.output_height) {
        JSAMPROW row = buf + (size_t)cinfo.output_scanline * stride;
        jpeg_read_scanlines(&cinfo, &row, 1);
    }

    *out_w = (int)cinfo.output_width;
    *out_h = (int)cinfo.output_height;
    *out = buf;
    /* Destroy (not finish): finishing would drain the remaining scans. */
    jpeg_destroy_decompress(&cinfo);
    return 0;
}

/* Free a buffer returned by differ_jpeg_decode_truncated (same heap). */
void differ_jpeg_free(unsigned char *buf) {
    free(buf);
}
