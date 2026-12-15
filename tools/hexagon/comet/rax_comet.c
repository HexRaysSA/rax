// SPDX-License-Identifier: GPL-2.0-only
/* RAX Comet board glue. The eight UART registers have byte spacing. */
#include <linux/init.h>
#include <linux/memblock.h>
#include <linux/mm.h>
#include <linux/platform_device.h>
#include <linux/serial_8250.h>
#include <linux/serial_reg.h>

/*
 * Linux 6.12 Comet sets min_low_pfn and max_low_pfn, leaving FLATMEM's
 * map length at zero. Publish the board's contiguous zone, excluding the
 * reserved DMA pool, before the first arch_initcall uses vmap().
 */
static int __init rax_comet_ram(void)
{
	if (!max_mapnr)
		set_max_mapnr(max_low_pfn - min_low_pfn);
	return 0;
}
early_initcall(rax_comet_ram);

static struct plat_serial8250_port ports[] = {
	{
		.mapbase = 0xf0000000,
		.uartclk = 1843200,
		.iotype = UPIO_MEM,
		.flags = UPF_IOREMAP | UPF_SKIP_TEST | UPF_FIXED_TYPE | UPF_BOOT_AUTOCONF,
		.type = PORT_16550A,
		/* No IRQ line. The standard 8250 driver uses its polling timer. */
	},
	{ }
};

static int __init rax_comet_init(void)
{
	struct platform_device *pdev;

	pdev = platform_device_register_data(NULL, "serial8250", PLATFORM_DEVID_AUTO,
					     ports, sizeof(ports));
	return PTR_ERR_OR_ZERO(pdev);
}
arch_initcall(rax_comet_init);
