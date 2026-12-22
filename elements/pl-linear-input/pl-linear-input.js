window.PLLinearInput = function (id) {
  const linearInput = document.getElementById(id);
  if (!linearInput || linearInput.dataset.initialized === 'true') return;
  linearInput.dataset.initialized = 'true';

  const slot = linearInput?.querySelector('.pl-linear-input-help-slot');
  // Bootstrap removes title when it initializes the native popover. Select
  // its stable data attribute instead, and preserve the existing button.
  const button = linearInput?.querySelector(
    '.pl-linear-input-help-source .pl-symbolic-input > button[data-bs-toggle="popover"]',
  );
  if (slot && button) {
    button.classList.add('pl-linear-input-help');
    button.setAttribute('aria-label', 'Symbolic input help');
    slot.replaceWith(button);
  }

  const keyboardButton = linearInput.querySelector('.pl-linear-input-keyboard');
  const fields = linearInput.querySelectorAll('.pl-linear-input-body math-field');
  if (!keyboardButton || fields.length === 0) return;

  let activeField = fields[0];
  for (const field of fields) {
    field.mathVirtualKeyboardPolicy = 'manual';
    field.addEventListener('focusin', () => {
      activeField = field;
    });
  }

  // Preserve the current cell's selection when the pointer opens the keyboard.
  keyboardButton.addEventListener('pointerdown', (event) => event.preventDefault());
  keyboardButton.addEventListener('click', () => {
    activeField.focus();
    activeField.executeCommand('toggleVirtualKeyboard');
  });

  const updateKeyboardState = () => {
    keyboardButton.setAttribute(
      'aria-pressed',
      String(window.mathVirtualKeyboard?.visible ?? false),
    );
  };
  window.mathVirtualKeyboard?.addEventListener('virtual-keyboard-toggle', updateKeyboardState);
  updateKeyboardState();
};
